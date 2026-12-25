// FORMA original CPU rasterizer. No scene/rendering engine, no external graphics library.
// Geometry, z-buffer, PCF shadows, smooth normals and GGX shading implemented here.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
constexpr float PI=3.14159265359f;
struct V{float x=0,y=0,z=0; V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};}V operator*(float a)const{return{x*a,y*a,z*a};}V operator/(float a)const{return{x/a,y/a,z/a};}};
V mul(V a,V b){return{a.x*b.x,a.y*b.y,a.z*b.z};}float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}V cross(V a,V b){return{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}V norm(V a){return a/std::sqrt(std::max(1e-16f,dot(a,a)));}float sat(float x){return std::max(0.f,std::min(1.f,x));}V mix(V a,V b,float t){return a*(1-t)+b*t;}float noise(V p){return std::sin(dot(p,{143.1f,191.7f,157.4f}))*std::sin(dot(p,{211.3f,127.2f,269.5f}));}
struct Vertex{V p,n,c;float u,v;};
struct Face{uint32_t a,b,c,mat;};
struct Mat{V color;float rough,metal,subsurface,kind,emission;};
// FM3D preserves its material layout. Negative subsurface encodes opacity,
// including -0.0 for invisible material. Positive values still describe skin.
float opacity(const Mat& m){return std::signbit(m.subsurface)?sat(-m.subsurface):1.f;}
struct Pix{float depth=-1e20f;V p,n,c;float u=0,v=0;int mat=-1,face=-1;};
// Self-contained texture decoding consumes RGB bytes supplied by scene_io.py.
// Color is linearized BEFORE bilinear interpolation; ORM/normal stay linear.
float linear(float x){return x<=.04045f?x/12.92f:std::pow((x+.055f)/1.055f,2.4f);}
struct Texture{
 uint32_t w=0,h=0;std::vector<V> pixels;
 bool present()const{return !pixels.empty();}
 V sample(float u,float v)const{
  if(!present())return {1,1,1};
  float x=(u-std::floor(u))*w-.5f,y=(v-std::floor(v))*h-.5f;
  int ix=(int)std::floor(x),iy=(int)std::floor(y);float tx=x-ix,ty=y-iy;
  auto at=[&](int a,int b){a=(a%(int)w+w)%w;b=(b%(int)h+h)%h;return pixels[b*w+a];};
  return mix(mix(at(ix,iy),at(ix+1,iy),tx),mix(at(ix,iy+1),at(ix+1,iy+1),tx),ty);
 }
};
struct Maps{float normalScale=.14f,occlusionStrength=1;Texture color,orm,normal;};
bool readTexture(std::ifstream&f,Texture&t,bool color){
 uint32_t channels;f.read((char*)&t.w,4);f.read((char*)&t.h,4);f.read((char*)&channels,4);
 if(!f)return false;if(t.w==0&&t.h==0&&channels==0)return true;
 if(t.w==0||t.h==0||t.w>16384||t.h>16384||channels!=3)return false;
 size_t count=(size_t)t.w*t.h;std::vector<unsigned char>bytes(count*3);f.read((char*)bytes.data(),bytes.size());if(!f)return false;
 t.pixels.resize(count);for(size_t i=0;i<count;i++){V c={bytes[3*i]/255.f,bytes[3*i+1]/255.f,bytes[3*i+2]/255.f};if(color)c={linear(c.x),linear(c.y),linear(c.z)};t.pixels[i]=c;}return true;
}
bool readMaps(std::ifstream&f,std::vector<Maps>&maps){
 char tag[4];f.read(tag,4);if(f.gcount()==0)return true;
 if(!f||std::string(tag,4)!="TEX0")return false;
 uint32_t version,count;f.read((char*)&version,4);f.read((char*)&count,4);if(!f||version!=1||count!=maps.size())return false;
 for(auto&m:maps){f.read((char*)&m.normalScale,4);f.read((char*)&m.occlusionStrength,4);if(!f||!readTexture(f,m.color,true)||!readTexture(f,m.orm,false)||!readTexture(f,m.normal,false))return false;}return true;
}
struct UVFrame{V tangent,bitangent;bool valid=false;};
std::vector<UVFrame> uvFrames(const std::vector<Vertex>&v,const std::vector<Face>&f){
 std::vector<UVFrame>out(f.size());for(size_t i=0;i<f.size();i++){auto a=v[f[i].a],b=v[f[i].b],c=v[f[i].c];V e1=b.p-a.p,e2=c.p-a.p;
 float du1=b.u-a.u,dv1=b.v-a.v,du2=c.u-a.u,dv2=c.v-a.v,det=du1*dv2-du2*dv1;
 if(std::abs(det)<1e-12f)continue;out[i].tangent=(e1*dv2-e2*dv1)/det;out[i].bitangent=(e2*du1-e1*du2)/det;out[i].valid=true;}return out;
}
V mappedNormal(V n,const UVFrame&frame,V sample,float strength){
 if(!frame.valid)return n;V t=frame.tangent-n*dot(n,frame.tangent);if(dot(t,t)<1e-16f)return n;t=norm(t);
 // Gram-Schmidt plus UV handedness handles mirrored charts and smooth normals.
 V b=cross(n,t);if(dot(b,frame.bitangent)<0)b=b*-1.f;
 V local={(sample.x*2-1)*strength,(sample.y*2-1)*strength,sample.z*2-1};return norm(t*local.x+b*local.y+n*local.z);
}
struct Basis{V right,up,forward,center;float scale;int width,height;float focal=0,distance=0;};
struct Proj{float x,y,z;float invw=1;};
Proj project(V p,const Basis& b){
 V q=p-b.center;float z=dot(q,b.forward);
 float inv=b.focal>0?1.f/std::max(.001f,b.distance-z):1.f;
 float s=b.focal>0?b.focal*inv:b.scale;
 return{dot(q,b.right)*s+b.width*.5f,b.height*.5f-dot(q,b.up)*s,z,inv};
}
void correctWeights(const Proj&a,const Proj&b,const Proj&c,float&u,float&v){
 if(a.invw==1.f&&b.invw==1.f&&c.invw==1.f)return;
 float r=1-u-v;float sum=u*a.invw+v*b.invw+r*c.invw;
 u=u*a.invw/sum;v=v*b.invw/sum;
}
float edge(float ax,float ay,float bx,float by,float x,float y){return (x-ax)*(by-ay)-(y-ay)*(bx-ax);}
// Sample coverage independently for each blocker and light direction. The
// depth map still keeps opaque blockers that lie behind a transmitted ray.
static float coverageSample(uint32_t pixel,float depth,uint32_t sample){
 // Depth seeds individual folds independently of mesh submission order.
 uint32_t zbits;std::memcpy(&zbits,&depth,sizeof(zbits));
 uint32_t t=pixel ^ (zbits*0x9e3779b9u) ^ ((sample+1)*0x85ebca6bu);
 t^=t>>16;t*=0x7feb352du;t^=t>>15;t*=0x846ca68bu;t^=t>>16;
 return float(t>>8)*(1.f/16777216.f);
}
struct Shadow{int size=1400;Basis b;std::vector<float>d;};
void shadows(Shadow& s,const std::vector<Vertex>&verts,const std::vector<Face>&faces,V light,const std::vector<Mat>&mats,uint32_t sample){
    s.b.forward=norm(light);s.b.right=norm(cross({0,1,0},s.b.forward));s.b.up=cross(s.b.forward,s.b.right);V low={1e8f,1e8f,1e8f},high=low*-1.f;
    for(auto&v:verts){
        V q=v.p;
        low={std::min(low.x,q.x),std::min(low.y,q.y),std::min(low.z,q.z)};
        high={std::max(high.x,q.x),std::max(high.y,q.y),std::max(high.z,q.z)};
    }
    s.b.center=(low+high)*.5f;s.b.width=s.b.height=s.size;
    V dim=high-low;
    s.b.scale=s.size/std::max(.01f,1.016f*std::sqrt(dot(dim,dim)));s.d.assign(s.size*s.size,-1e20f);
    std::vector<Proj> pp;pp.reserve(verts.size());for(auto&v:verts)pp.push_back(project(v.p,s.b));
    for(auto&f:faces){float alpha=opacity(mats[f.mat]);if(alpha<=0)continue;auto a=pp[f.a],b=pp[f.b],c=pp[f.c];float ar=edge(a.x,a.y,b.x,b.y,c.x,c.y);if(std::abs(ar)<1e-9f)continue;
      int x0=std::max(0,(int)std::floor(std::min({a.x,b.x,c.x}))),x1=std::min(s.size-1,(int)std::ceil(std::max({a.x,b.x,c.x}))),y0=std::max(0,(int)std::floor(std::min({a.y,b.y,c.y}))),y1=std::min(s.size-1,(int)std::ceil(std::max({a.y,b.y,c.y})));
      for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){float px=x+.5f,py=y+.5f;float w0=edge(b.x,b.y,c.x,c.y,px,py)/ar,w1=edge(c.x,c.y,a.x,a.y,px,py)/ar,w2=1-w0-w1;if(w0<0||w1<0||w2<0)continue;
        float z=w0*a.z+w1*b.z+w2*c.z;
        if(alpha<1 && coverageSample(y*s.size+x,z,sample)>=alpha)continue;
        s.d[y*s.size+x]=std::max(s.d[y*s.size+x],z);}
    }
}
float visibility(const Shadow&s,V p,V n){auto q=project(p+n*.0007f,s.b);int x=(int)q.x,y=(int)q.y;if(x<3||y<3||x>=s.size-3||y>=s.size-3)return 1;float nl=dot(n,s.b.forward);float dx=0,dy=0;if(std::abs(nl)>.12f){dx=-dot(n,s.b.right)/(nl*s.b.scale);dy=dot(n,s.b.up)/(nl*s.b.scale);}float total=0;for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){float z=s.d[(y+j)*s.size+x+i];float receiver=q.z+dx*(x+i+.5f-q.x)+dy*(y+j+.5f-q.y);total+=(z>receiver+.0014f)?0.f:1.f;}return .12f+.88f*total/25.f;}
// The nearest opaque fragment owns the z-buffer. A sparse per-pixel list
// stores only visible transparent hits, in far-to-near order. No layer cap.
struct Layers{
 struct Hit{float depth;int face,next;};
 std::vector<Proj> coords;
 std::vector<int> heads;
 std::vector<Hit> hits;
 void insert(int i,float z,int face){
   int *slot=&heads[i];
   while(*slot>=0 && hits[*slot].depth<z)slot=&hits[*slot].next;
   int next=*slot;
   *slot=int(hits.size());
   hits.push_back({z,face,next});
 }
};
// Evaluate shared edges symmetrically and use a half-open fill rule so
// adjacent triangles in one sheet never apply opacity twice at a seam.
static double side(Proj a,Proj b,double x,double y){
 return (x-a.x)*(b.y-y)-(y-a.y)*(b.x-x);
}
static bool acceptEdge(double value,Proj a,Proj b,bool reversed){
 if(value!=0)return reversed?value<0:value>0;
 return (a.y<b.y || (a.y==b.y && a.x>b.x))!=reversed;
}
Pix interpolate(const std::vector<Vertex>&v,const Face&t,int face,float z,float u,float w){
 const auto &a=v[t.a],&b=v[t.b],&c=v[t.c];float r=1-u-w;
 Pix p;p.depth=z;p.mat=int(t.mat);p.face=face;
 p.p=a.p*u+b.p*w+c.p*r;p.n=norm(a.n*u+b.n*w+c.n*r);
 p.c=a.c*u+b.c*w+c.c*r;p.u=a.u*u+b.u*w+c.u*r;p.v=a.v*u+b.v*w+c.v*r;
 return p;
}
Layers raster(std::vector<Pix>&buf,const Basis&base,const std::vector<Vertex>&v,
              const std::vector<Face>&f,const std::vector<Mat>&m,int mode){
 Layers layers;auto &p=layers.coords;p.reserve(v.size());
 for(auto&x:v)p.push_back(project(x.p,base));
 bool transparent=false;
 for(int pass=0;pass<2;++pass){
   if(pass==1){if(!transparent)break;layers.heads.assign(buf.size(),-1);}
   for(auto&t:f){
     float alpha=mode==1?1.f:opacity(m[t.mat]);
     if(alpha<=0)continue;
     if(alpha<1)transparent=true;
     if((alpha<1)!=(pass==1))continue;
     auto a=p[t.a],b=p[t.b],c=p[t.c];
     float ar=edge(a.x,a.y,b.x,b.y,c.x,c.y);
     if(std::abs(ar)<1e-8f)continue;
     int x0=std::max(0,(int)std::floor(std::min({a.x,b.x,c.x}))),x1=std::min(base.width-1,(int)std::ceil(std::max({a.x,b.x,c.x})));
     int y0=std::max(0,(int)std::floor(std::min({a.y,b.y,c.y}))),y1=std::min(base.height-1,(int)std::ceil(std::max({a.y,b.y,c.y})));
     int face=int(&t-f.data());
     for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
       float px=x+.5f,py=y+.5f;
       if(pass && (!acceptEdge(side(b,c,px,py),b,c,ar<0) ||
                   !acceptEdge(side(c,a,px,py),c,a,ar<0) ||
                   !acceptEdge(side(a,b,px,py),a,b,ar<0)))continue;
       float u=edge(b.x,b.y,c.x,c.y,px,py)/ar,w=edge(c.x,c.y,a.x,a.y,px,py)/ar,r=1-u-w;
       if(!pass && (u<-.00001f||w<-.00001f||r<-.00001f))continue;
       correctWeights(a,b,c,u,w);r=1-u-w;
       float z=u*a.z+w*b.z+r*c.z;
       int i=y*base.width+x;auto&pxl=buf[i];
       if(pass){if(z>pxl.depth)layers.insert(i,z,face);}
       else if(z>=pxl.depth)pxl=interpolate(v,t,face,z,u,w);
     }
   }
 }
 return layers;
}
// Composite in linear light before tone mapping. Mode 2 emits coverage;
// mode 3 emits straight foreground RGB for pairing with that coverage.
template<class Shade>
V composite(const Layers&layers,const Pix&solid,int i,int x,int y,int mode,
            const std::vector<Vertex>&v,const std::vector<Face>&f,
            const std::vector<Mat>&m,V background,Shade shade){
 float coverage=solid.mat>=0?1.f:0.f;
 V color=mode==3?V{}:background;
 if(mode!=2 && solid.mat>=0)color=shade(solid);
 for(int j=layers.heads.empty()?-1:layers.heads[i];j>=0;j=layers.hits[j].next){
   const auto &hit=layers.hits[j];const Face&t=f[hit.face];float alpha=opacity(m[t.mat]);
   coverage+=(1-coverage)*alpha;
   if(mode==2)continue;
   auto a=layers.coords[t.a],b=layers.coords[t.b],c=layers.coords[t.c];
   float ar=edge(a.x,a.y,b.x,b.y,c.x,c.y);
   float u=edge(b.x,b.y,c.x,c.y,x+.5f,y+.5f)/ar,w=edge(c.x,c.y,a.x,a.y,x+.5f,y+.5f)/ar;
   correctWeights(a,b,c,u,w);
   color=mix(color,shade(interpolate(v,t,hit.face,hit.depth,u,w)),alpha);
 }
 if(mode==2)return {coverage,coverage,coverage};
 return mode==3 && coverage>0?color/coverage:color;
}
V direct(V n,V view,V l,V albedo,const Mat&m,V radiance,float vis,V tangent){
    float nl=std::max(0.f,dot(n,l)),nv=std::max(.001f,dot(n,view));V h=norm(view+l);float nh=std::max(0.f,dot(n,h)),vh=sat(dot(view,h));float rough=std::max(.055f,m.rough),alpha=rough*rough,a2=alpha*alpha;float den=nh*nh*(a2-1)+1;float D=a2/std::max(.000001f,PI*den*den);float k=(rough+1)*(rough+1)/8;float G=(nl/(nl*(1-k)+k))*(nv/(nv*(1-k)+k));V F0=mix({.032f,.032f,.032f},albedo,m.metal);V F=F0+ (V{1,1,1}-F0)*std::pow(1-vh,5.f);V spec=F*(D*G/std::max(.0001f,4*nl*nv));
    if((int)m.kind==2){float th=dot(tangent,h);float aniso=std::pow(std::sqrt(std::max(0.f,1-th*th)),60.f)*.09f;spec=spec*.65f+V{.12f,.10f,.15f}*aniso;}
    V diffuse=albedo*((1-m.metal)/PI);float wrap=std::max(0.f,(dot(n,l)+.35f)/1.35f);V scatter=mul(albedo,{1.f,.41f,.30f})*(std::max(0.f,m.subsurface)*wrap*(1-nl)*.58f);return mul((diffuse+spec)*(nl*vis)+scatter*(.45f+.55f*vis),radiance);
}
float tone(float x){return sat((x*(2.51f*x+.03f))/(x*(2.43f*x+.59f)+.14f));}float srgb(float x){return x<=.0031308f?12.92f*x:1.055f*std::pow(x,1/2.4f)-.055f;}
int main(int argc,char**argv){
 if(argc<4){std::cerr<<"scene.f3 output.ppm width [height yaw pitch centerY extent mode]\n";return 2;}
 std::ifstream file(argv[1],std::ios::binary);char magic[4];file.read(magic,4);if(std::string(magic,4)!="FM3D")return 3;uint32_t nv,nt,nm;file.read((char*)&nv,4);file.read((char*)&nt,4);file.read((char*)&nm,4);std::vector<Vertex>v(nv);std::vector<Face>f(nt);std::vector<Mat>m(nm);file.read((char*)v.data(),nv*sizeof(Vertex));file.read((char*)f.data(),nt*sizeof(Face));file.read((char*)m.data(),nm*sizeof(Mat));if(!file){std::cerr<<"invalid arrays\n";return 4;}
 std::vector<Maps>maps(nm);if(!readMaps(file,maps)){std::cerr<<"invalid TEX0 block\n";return 5;}auto frames=uvFrames(v,f);
 int w=std::stoi(argv[3]),h=argc>4?std::stoi(argv[4]):w;float yaw=argc>5?std::stof(argv[5]):0,pitch=argc>6?std::stof(argv[6]):0,cy=argc>7?std::stof(argv[7]):1.46f,ext=argc>8?std::stof(argv[8]):.87f;int mode=argc>9?std::stoi(argv[9]):0;yaw*=PI/180;pitch*=PI/180;
 Basis b;b.forward=norm({std::sin(yaw)*std::cos(pitch),std::sin(pitch),std::cos(yaw)*std::cos(pitch)});b.right=norm(cross({0,1,0},b.forward));b.up=cross(b.forward,b.right);b.center={0,cy,.025f};b.scale=h/ext;b.width=w;b.height=h;
 Shadow key,back;V L0=norm({-.7f,.8f,1.15f}),L1=norm({.8f,.24f,.8f}),L2=norm({.40f,.60f,-1.f});if(mode!=2){shadows(key,v,f,L0,m,0);shadows(back,v,f,L2,m,1);}
 std::vector<Pix>buf(w*h);auto layers=raster(buf,b,v,f,m,mode);std::vector<unsigned char>rgb(w*h*3);
 #pragma omp parallel for schedule(dynamic,8)
 for(int y=0;y<h;y++)for(int x=0;x<w;x++){int ix=y*w+x;const auto&p=buf[ix];V col;
   if(p.mat<0){float dx=(x-w*.5f)/w,dy=(y-h*.45f)/h,vign=1-.6f*(dx*dx+dy*dy);col={.013f*vign,.012f*vign,.019f*vign};}
   col=composite(layers,p,ix,x,y,mode,v,f,m,col,[&](const Pix&p){
     V col;Mat a=m[p.mat];const Maps&mapsForMat=maps[p.mat];V base=mul(a.color,p.c),n=p.n,view=b.forward,geometryNormal=p.n;float textureAO=1;
     if(mode==1){base={.34f,.35f,.36f};a.metal=0;a.rough=.62f;a.subsurface=0;a.kind=0;a.emission=0;}
     else {
       if(mapsForMat.color.present())base=mul(base,mapsForMat.color.sample(p.u,p.v));
       if(mapsForMat.orm.present()){V orm=mapsForMat.orm.sample(p.u,p.v);a.rough*=orm.y;a.metal*=orm.z;textureAO=1+sat(mapsForMat.occlusionStrength)*(orm.x-1);}
       if(mapsForMat.normal.present())n=mappedNormal(n,frames[p.face],mapsForMat.normal.sample(p.u,p.v),mapsForMat.normalScale);
     }
     if(dot(geometryNormal,view)<0){n=n*-1.f;geometryNormal=geometryNormal*-1.f;}
     float detail=noise(p.p*460.f);if((int)a.kind==1&&!mapsForMat.normal.present()){base=base*(1+detail*.003f);n=norm(n+V{detail*.002f,noise(p.p*620.f)*.0015f,noise(p.p*390.f)*.001f});}
     if((int)a.kind==3&&!mapsForMat.color.present()){float weave=std::sin(p.u*2400)*std::sin(p.v*2600);base=base*(.97f+.03f*weave);}
     float ao=0;const int dirs[12][2]={{1,0},{-1,0},{0,1},{0,-1},{1,1},{-1,1},{-1,-1},{1,-1},{2,1},{1,2},{-2,-1},{-1,-2}};
     for(auto&d:dirs){int xx=x+d[0]*6,yy=y+d[1]*6;if(xx<0||yy<0||xx>=w||yy>=h)continue;const auto&q=buf[yy*w+xx];float delta=q.depth-p.depth;if(q.mat>=0&&delta>.0015f&&delta<.055f)ao+=1-delta/.055f;}
     ao=1-.36f*ao/12;float hemi=.12f+.13f*sat(n.y*.5f+.5f);col=base*(hemi*ao*textureAO);
     V tangent=norm(V{0,1,0}-n*n.y);col=col+direct(n,view,L0,base,a,{3.4f,2.95f,3.12f},visibility(key,p.p,geometryNormal),tangent);
     col=col+direct(n,view,L1,base,a,{.8f,.78f,.96f},1,tangent);
     col=col+direct(n,view,L2,base,a,{2.4f,1.9f,3.4f},visibility(back,p.p,geometryNormal),tangent);
     return col+base*a.emission;
   });
   float c[3]={col.x,col.y,col.z};for(int k=0;k<3;k++)rgb[ix*3+k]=(unsigned char)std::round((mode==2?sat(c[k]):srgb(tone(c[k])))*255);
 }
 std::ofstream out(argv[2],std::ios::binary);out<<"P6\n"<<w<<" "<<h<<"\n255\n";out.write((char*)rgb.data(),rgb.size());std::cout<<"rendered "<<nt<<" triangles at "<<w<<"x"<<h<<"\n";
 return 0;
}
