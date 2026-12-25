// FORMA studio lighting. Reuse the project's CPU triangle rasterizer and UV sampler.
#define main forma_rasterizer_main
#include "software_render.cpp"
#undef main
#include <cstdlib>
#include <limits>
static float sm(float a,float b,float t){float x=sat((t-a)/(b-a));return x*x*(3-2*x);}
float lum(V a){return dot(a,{.2126f,.7152f,.0722f});}
// Shadow budget is fixed per scene, independent of how many parts a subject has.
struct Field{float key=0,ao=0,sky=0,count=0,weight=0;};
struct Data{std::vector<Vertex> v;std::vector<Face> f;std::vector<Mat> m;std::vector<Maps> maps;std::vector<UVFrame> frames,shared;};
void readscene(const char*path,Data& d){
 std::ifstream file(path,std::ios::binary);char magic[4];file.read(magic,4);if(!file||std::string(magic,4)!="FM3D")throw std::runtime_error("scene");
 uint32_t nv=0,nt=0,nm=0;file.read((char*)&nv,4);file.read((char*)&nt,4);file.read((char*)&nm,4);
 if(nv>20000000||nt>30000000||nm>5000)throw std::runtime_error("limits");
 d.v.resize(nv);d.f.resize(nt);d.m.resize(nm);d.maps.resize(nm);
 file.read((char*)d.v.data(),nv*sizeof(Vertex));file.read((char*)d.f.data(),nt*sizeof(Face));file.read((char*)d.m.data(),nm*sizeof(Mat));
 if(!file||!readMaps(file,d.maps))throw std::runtime_error("truncated scene");
 for(auto t:d.f)if(std::max({t.a,t.b,t.c})>=nv||t.mat>=nm)throw std::runtime_error("bad indices");
 d.frames=uvFrames(d.v,d.f);
 d.shared.resize(nv);
 for(size_t j=0;j<d.f.size();++j){
   auto t=d.f[j];const auto &a=d.frames[j];if(!a.valid)continue;
   for(uint32_t i:{t.a,t.b,t.c}){
     auto &s=d.shared[i];s.tangent=s.tangent+norm(a.tangent);
     s.bitangent=s.bitangent+norm(a.bitangent);s.valid=true;
   }
 }
 for(auto& s:d.shared)if(s.valid){s.tangent=norm(s.tangent);s.bitangent=norm(s.bitangent);}
}
// Stratified virtual softbox and hemisphere depth maps. The smooth occlusion
// field is attached to vertices and reusable for the complete orbit.
void bake(const Data& d,const char*path,int samples){
 int n=d.v.size(),h=std::max(4,samples/2);
 std::vector<std::vector<Field>> bands(6,std::vector<Field>(n));
 #pragma omp parallel for num_threads(6) schedule(dynamic,1)
 for(int j=0;j<samples+h;j++){
   int idx=0;
   #ifdef _OPENMP
   idx=omp_get_thread_num();
   #endif
   auto &g=bands[idx];bool key=j<h;float a=2.39996323f*j,u=(j-h+.5f)/samples;
   float radius=std::sqrt((j+.5f)/h);
   V l=key?norm(V{-.52f+.66f*radius*std::cos(a),.85f+.64f*radius*std::sin(a),1.f}):
    V{std::sqrt(4*u*(1-u))*std::sin(a),2*u-1,std::sqrt(4*u*(1-u))*std::cos(a)};
   Shadow sh;sh.size=key?1472:1000;shadows(sh,d.v,d.f,l,d.m,j);
   for(int i=0;i<n;i++){
     auto v=d.v[i];float nl=dot(v.n,l);
     if(!key&&nl<.02f)continue;
     auto p=project(v.p+v.n*.00085f,sh.b);
     int x=(int)p.x,y=(int)p.y;float occ=0;
     if(x>=0&&x<sh.size&&y>=0&&y<sh.size){
       float diff=sh.d[y*sh.size+x]-p.z;
       occ=sm(.0009f,.0032f,diff);if(!key)occ*=1-sm(.018f,.13f,diff);
     }
     if(key){g[i].key+=(1-occ);g[i].count+=1;}
     else {g[i].ao+=(1-occ)*nl;g[i].weight+=nl;g[i].sky+=(1-occ)*nl*sat(l.y*.5f+.5f);}
   }
 }
 std::vector<V> values(n);
 for(int i=0;i<n;i++){
    Field a;
    for(auto &b:bands){a.ao+=b[i].ao;a.key+=b[i].key;a.weight+=b[i].weight;a.count+=b[i].count;a.sky+=b[i].sky;}
    values[i]={a.key/std::max(1.f,a.count),a.ao/std::max(.01f,a.weight),a.sky/std::max(.01f,a.weight)};
 }
 std::vector<float> count(n,0);
 for(auto t:d.f)for(auto j:{t.a,t.b,t.c})count[j]+=2;
 for(int k=0;k<4;k++){
  std::vector<V> tmp(n);
  for(auto t:d.f){
    tmp[t.a]=tmp[t.a]+values[t.b]+values[t.c];
    tmp[t.b]=tmp[t.b]+values[t.a]+values[t.c];
    tmp[t.c]=tmp[t.c]+values[t.a]+values[t.b];
  }
  for(int i=0;i<n;i++)if(count[i])values[i]=mix(values[i],tmp[i]/count[i],.58f);
 }
 std::ofstream out(path,std::ios::binary);out.write((char*)values.data(),n*sizeof(V));
}
float aoSS(const std::vector<Pix>& buf,int x,int y,const Basis& cam,const Pix&p,V n){
 float sum=0;
 constexpr int K=16;
 for(int i=0;i<K;i++){
  float a=i*2.39996f,r=.002f+.034f*(i+.5f)/K;
  int xx=x+int(std::round(r*cam.scale*std::cos(a))),yy=y+int(std::round(r*cam.scale*std::sin(a)));
  if(xx<0||yy<0||xx>=cam.width||yy>=cam.height)continue;
  auto &q=buf[yy*cam.width+xx];if(q.mat<0)continue;
  V d=q.p-p.p;float dist=std::sqrt(dot(d,d));if(dist<1e-5f)continue;
  sum+=std::max(0.f,dot(d,n)/dist-.10f)*(1-sm(.008,.066,dist));
 }
 return sat(1.f-sum*(1.18f/K));
}
float film(float a){a=std::max(.0f,a);return a<.70f?a:.70f+.30f*(1-std::exp(-3.333f*(a-.70f)));}
float gloss(V n,V eye,V l,float rough){
 auto h=norm(eye+l);float k=std::max(.085f,rough);
 return std::pow(sat(dot(n,h)),2.6f/(k*k*k+.002f));
}

V shade(const Pix&p, const Mat& material,const Maps& maps,const UVFrame&frame, V light,V eye,float sao,bool clay){
  Mat m=material;int kind=(int)m.kind;
  V base=mul(m.color,p.c);V n=p.n;float rough=m.rough,metal=m.metal;
  if(clay){base={.60f,.55f,.53f};rough=.62f;metal=0;kind=0;}
  else{
   if(maps.color.present())base=mul(base,maps.color.sample(p.u,p.v));
   if(maps.orm.present()){V orm=maps.orm.sample(p.u,p.v);rough*=orm.y;metal*=orm.z;sao*=1+maps.occlusionStrength*(orm.x-1);}
   if(maps.normal.present())n=mappedNormal(n,frame,maps.normal.sample(p.u,p.v),maps.normalScale);
  }
  if(dot(n,eye)<0)n=n*-1;
  float nv=sat(dot(n,eye)),fr=std::pow(1-nv,3.f);
  float ao=sat(light.y*.74f+light.z*.30f+.08f)*sao;
  float occ=.12f+.88f*ao;
  V l=norm({-.52f,.85f,1.f}), fill=norm({.78f,.28f,.73f}),rim=norm({.6f,.63f,-.87f});
  float key=sat((dot(n,l)+.24f)/1.24f)*(.10f+.90f*light.x);
  float side=sat((dot(n,fill)+.32f)/1.32f);
  float edge=sat(dot(n,rim));
  V bounce=mix({.28f,.18f,.22f},{.36f,.36f,.48f},sat(n.y*.65f+.43f));
  V irradiance = bounce*(.635f*occ)+V{.80f,.713f,.678f}*(key*(.74f+.26f*sao))
               +V{.189f,.184f,.252f}*(side*occ)+V{.56f,.53f,.81f}*(edge*ao);
  if(kind==1)irradiance=irradiance+V{.105f,.066f,.062f}*(.18f+.82f*sat(1-key))*(.38f+.62f*ao);
  if(kind==5)irradiance=mix(irradiance,{1,1,1},.54f);
  float broad=gloss(n,eye,l,std::max(.38f,rough)),thin=gloss(n,eye,fill,std::max(.32f,rough));
  float power=.14f*std::pow(1-rough,1.5f)+.009f;
  V spec=V{1.f,.90f,.86f}*broad*power*light.x+V{.85f,.85f,1.f}*thin*power*.56f*ao;
  V border=mix({.95f,.67f,.53f},{.71f,.75f,.92f},sat(n.x+.5f));
  float glancing=fr*(.15f+.85f*sat(.8f*n.y+.24f+std::abs(n.x)*.5f));
  if(kind==1){
    // Small warm key reflection and diffuse soft fill for painted resin.
    float glint=gloss(n,eye,norm(V{-.70f,.70f,.84f}),.33f);
    spec=spec*.69f+V{.075f,.056f,.044f}*(glint*light.x);
    irradiance=irradiance+V{.069f,.070f,.075f}*(ao*sat(n.z+.08f));
  }
  if(kind==2){
    spec=spec*.65f;
    V dir=frame.valid?norm(frame.bitangent-n*dot(n,frame.bitangent)):norm(V{0,1,0}-n*n.y);
    float band=std::pow(sat(1-std::abs(dot(dir,norm(eye+l)))*.7f),9.f);
    float catchLight=std::pow(sat(1.f-std::abs(dot(dir,norm(eye+rim)))*.65f),13.f);
    spec=spec+V{.175f,.134f,.105f}*(band*light.x*sat(n.y+.55f)*sat(dot(n,l)))+
        V{.185f,.16f,.166f}*(catchLight*edge*ao);
    base=base*.92f;
  }
  if(kind==3)spec=spec*.83f+border*(.028f*std::pow(1-nv,2.f)*ao);
  if(kind==5)spec=spec*.05f;
  float glow=(kind==2?.28f:(kind==1?.15f:.12f));
  // Narrow warm strip on one side, feathered by horizon and local occlusion.
  float strip=std::pow(sat(dot(n,norm(V{-.96f,.19f,-.28f}))),3.2f)*ao;
  if(kind!=5 && !clay){
    spec=spec+V{1.f,.79f,.54f}*(strip*sat(1.25f-1.34f*nv)*(kind==2?.19f:.27f)*(.33f+.67f*sat(n.y+.68f)));
    if(kind==1){
       V h=norm(eye+norm(V{-.68f,.12f,.84f}));
       float line=std::exp(-132.f*(n.x-h.x)*(n.x-h.x)-3.7f*(n.y-h.y)*(n.y-h.y));
       spec=spec+V{.079f,.061f,.052f}*(line*sat(dot(n,h))*ao*light.x);
    }
  }
  V result=mul(base,irradiance)+spec+border*((.006f+glancing*glow)*ao*(.18f+.82f*sm(-.35f,.75f,n.y)));
  if(metal>.0f||kind==4){
   V refl=n*(2*dot(n,eye))-eye;
   float lights=sm(.56f,.69f,refl.y)+sm(.34f,.43f,refl.x)*sm(.82f,.72f,refl.x);
   float line=sm(.92f,.99f,std::abs(refl.y+.18f*refl.x));
   V polished=mul(mix(base,{1.f,.96f,.99f},.34f+fr*.36f),mix({.13f,.10f,.18f},{1.4f,1.36f,1.52f},sat(lights+line)))*(.43f+.57f*ao);
   result=mix(result,polished,metal)+V{.93f,.87f,1.f}*((lights+.5f*line)*.32f+broad*.24f)*(.14f+.86f*metal)*(.6f+.4f*ao);
  }
  return result;
}

// Contact with an implicit plane, sampled in screen space from the current
// geometry. Keep the shadow out of unassociated RGB and alpha outputs.
std::vector<float> contactField(const Data& d,const Basis& b,float floor,int stride,int width,int height){
 std::vector<float> result(width*height,0.f);
 for(float band : { .009f, .045f, .135f }){
    std::vector<float> layer(width*height,0.f);
    for(auto &v:d.v){
      float over=v.p.y-floor;
      if(over>band*2.7f)continue;
      auto a=project({v.p.x+.37f*over,floor,v.p.z-.58f*over},b);
      int x=std::lround(a.x/stride),y=std::lround(a.y/stride);
      if(x<0||x>=width||y<0||y>=height)continue;
      layer[y*width+x]=std::max(layer[y*width+x],std::exp(-over/band));
    }
    // Three box passes approximate the penumbra from a broad area light.
    float fade=(band<.02f?.61f:(band<.06f?.41f:.34f));
    std::vector<float> tmp(width*height);
    for(int pass=0;pass<3;pass++){
      int rx=std::max(1,int(band*b.scale/stride*.77f));
      int ry=std::max(1,int(rx*(.11f+std::abs(b.forward.y))));
      for(int y=0;y<height;++y){
        float s=0;for(int x=-rx;x<width;x++){
           if(x+rx<width)s+=layer[y*width+x+rx];
           if(x>rx)s-=layer[y*width+x-rx-1];
           if(x>=0)tmp[y*width+x]=s/(2*rx+1);
        }
      }
      for(int x=0;x<width;++x){
         float s=0;for(int y=-ry;y<height;y++){
             if(y+ry<height)s+=tmp[(y+ry)*width+x];
             if(y>ry)s-=tmp[(y-ry-1)*width+x];
             if(y>=0)layer[y*width+x]=s/(2*ry+1);
         }
      }
    }
    for(size_t i=0;i<result.size();i++)result[i]+=fade*std::pow(sat(layer[i]*2.9f),.72f);
 }
 return result;
}

int main(int argc,char**argv){
 if(argc<5){std::cerr<<"studio bake scene lights samples | studio view scene lights ppm w h yaw pitch x y z extent mode [roll]\n";return 1;}
 Data d;readscene(argv[2],d);
 if(std::string(argv[1])=="bake"){bake(d,argv[3],std::stoi(argv[4]));return 0;}
 if(argc<14)return 2;
 int w=std::stoi(argv[5]),h=std::stoi(argv[6]);
 std::vector<V> lights(d.v.size());std::ifstream field(argv[3],std::ios::binary);
 field.read((char*)lights.data(),lights.size()*sizeof(V));if(!field)return 4;
 float yaw=std::stof(argv[7])*PI/180,pitch=std::stof(argv[8])*PI/180,extent=std::stof(argv[12]);
 if(argc==16){std::cerr<<"Perspective needs focal length and camera distance together\n";return 6;}
 int mode=std::stoi(argv[13]);float roll=argc>14?std::stof(argv[14])*PI/180:0;
 Basis b;b.forward=norm({std::sin(yaw)*std::cos(pitch),std::sin(pitch),std::cos(yaw)*std::cos(pitch)});
 V right=norm({std::cos(yaw),0,-std::sin(yaw)});b.right=right*std::cos(roll)+cross(b.forward,right)*std::sin(roll);b.up=cross(b.forward,b.right);
 b.center={std::stof(argv[9]),std::stof(argv[10]),std::stof(argv[11])};b.scale=h/extent;b.width=w;b.height=h;
 if(argc>=17){
   b.focal=std::stof(argv[15]);b.distance=std::stof(argv[16]);
   if(!std::isfinite(b.focal) || !std::isfinite(b.distance) || b.focal<=0 || b.distance<=0)return 6;
   for(const auto& v:d.v)if(b.distance-dot(v.p-b.center,b.forward)<=.01f){
     std::cerr<<"Perspective would clip the mesh at the camera; choose a farther documented position.\n";return 6;
   }
   b.scale=b.focal/b.distance;
 }
 std::vector<Pix>buf(w*h);auto layers=raster(buf,b,d.v,d.f,d.m,mode);
 const auto &coords=layers.coords;
 std::vector<uint8_t> out(w*h*3);float floor=0;for(auto &v:d.v)floor=std::min(floor,v.p.y);auto ground=project({0,floor,0},b);
 const int stride=std::max(2,h/410),cw=w/stride+2,ch=h/stride+2;
 bool showGround=extent>1.72f&&pitch>-.01f&&pitch<.63f&&mode<2;
 auto contacts=showGround?contactField(d,b,floor,stride,cw,ch):std::vector<float>{};
 #pragma omp parallel for schedule(dynamic,12) num_threads(6)
 for(int y=0;y<h;y++)for(int x=0;x<w;x++){
  int i=y*w+x;auto&p=buf[i];V col;
  if(p.mat<0){
    float u=float(x)/w-.5f,v=float(y)/h;
    float q=std::exp(-4.f*(u*u+(v-.4f)*(v-.4f)));
    // Curved studio backdrop. Keep the light pool below the head.
    float pool=std::exp(-3.1f*(u*u+(v-.70f)*(v-.70f)));
    col=mix({.093f,.083f,.107f},{.59f,.537f,.552f},.52f*pool+.34f*v*v);
    if(showGround){
       float X=(x-ground.x)/b.scale,Y=(y-ground.y)/b.scale;
       float shadow=std::exp(-X*X*9-Y*Y*400)*.23f+std::exp(-X*X*22-Y*Y*3000)*.42f;
       float fx=x/(float)stride,fy=y/(float)stride;int j=int(fy)*cw+int(fx);
       fx-=int(fx);fy-=int(fy);
       float dark=(1-fy)*((1-fx)*contacts[j]+fx*contacts[j+1])+fy*((1-fx)*contacts[j+cw]+fx*contacts[j+cw+1]);
       col=col*(1-.87f*sat(.22f*shadow+dark));
    }
  }
  col=composite(layers,p,i,x,y,mode,d.v,d.f,d.m,col,[&](const Pix&p){
    auto t=d.f[p.face];auto a=coords[t.a],c=coords[t.b],e=coords[t.c];
    float ar=edge(a.x,a.y,c.x,c.y,e.x,e.y);
    float u=edge(c.x,c.y,e.x,e.y,x+.5f,y+.5f)/ar,v=edge(e.x,e.y,a.x,a.y,x+.5f,y+.5f)/ar;
    correctWeights(a,c,e,u,v);
    V s=lights[t.a]*u+lights[t.b]*v+lights[t.c]*(1-u-v);
    float ao=aoSS(buf,x,y,b,p,dot(p.n,b.forward)>0?p.n:p.n*-1.f);
    UVFrame fr=d.frames[p.face];
    if(fr.valid){
        const auto &A=d.shared[t.a],&B=d.shared[t.b],&C=d.shared[t.c];
        fr.bitangent=A.bitangent*u+B.bitangent*v+C.bitangent*(1-u-v);
        fr.tangent=A.tangent*u+B.tangent*v+C.tangent*(1-u-v);
    }
    return shade(p,d.m[p.mat],d.maps[p.mat],fr,s,b.focal>0?norm(b.center+b.forward*b.distance-p.p):b.forward,ao,mode==1);
  });
  float noiseD=((unsigned(x)*14867u+unsigned(y)*849991u+unsigned(y*x)*4001u)%131u)/131.f-.5f;
  float q[3]={col.x,col.y,col.z};for(int k=0;k<3;k++)out[i*3+k]=(uint8_t)std::round(255*sat(mode==2?q[k]:srgb(film(q[k]))+.0027f*noiseD));
 }
 std::ofstream result(argv[4],std::ios::binary);result<<"P6\n"<<w<<" "<<h<<"\n255\n";result.write((char*)out.data(),out.size());return !result;
}
