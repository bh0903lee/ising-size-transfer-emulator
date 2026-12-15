// CPU phi6 backend v1. No I/O, environment access, threads, or Python callbacks.
// Same checkerboard MALA transition law as frozen b3_model, different RNG stream.
// All arrays are contiguous doubles. Every exported operation catches exceptions.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
constexpr double PI=3.141592653589793238462643383279502884;
struct Engine {
    std::mt19937_64 rng;
    bool has_spare=false;
    double spare=0.;
    explicit Engine(uint64_t seed):rng(seed){}
    // Exactly representable open interval: 52 random bits plus half a bin.
    double uniform(){return (static_cast<double>(rng()>>12)+0.5)*0x1p-52;}
    double normal(){
        if(has_spare){has_spare=false;return spare;}
        const double radius=std::sqrt(-2.*std::log(uniform()));
        const double angle=2.*PI*uniform();
        spare=radius*std::sin(angle);has_spare=true;
        return radius*std::cos(angle);
    }
};
void error_text(char* out,size_t len,const char* msg) noexcept {
    if(out && len){std::strncpy(out,msg,len-1);out[len-1]='\0';}
}
size_t geometry(int B,int n){
    if(B<=0 || n<4 || n%2)throw std::invalid_argument("B>0 and even periodic side>=4 required");
    const size_t side=static_cast<size_t>(n);
    if(side>std::numeric_limits<size_t>::max()/side || static_cast<size_t>(B)>std::numeric_limits<size_t>::max()/(side*side))
        throw std::overflow_error("array geometry overflows size_t");
    return static_cast<size_t>(B)*side*side;
}
void finite_array(const double* p,size_t N){
    if(!p)throw std::invalid_argument("null array");
    for(size_t i=0;i<N;++i)if(!std::isfinite(p[i]))throw std::invalid_argument("nonfinite array input");
}
double pot(double x,double a,double b,double c){
    const double x2=x*x;return a*x2/2.+b*x2*x2/4.+c*x2*x2*x2/6.;
}
double force(double x,double neighbor,double a,double b,double c,double k){
    const double x2=x*x;return -(a*x+b*x*x2+c*x*x2*x2+k*(4.*x-neighbor));
}
double neighbor_sum(const double* x,size_t base,int r,int col,int n){
    const size_t rr=static_cast<size_t>(r)*n;
    return x[base+static_cast<size_t>((r+n-1)%n)*n+col]
          +x[base+static_cast<size_t>((r+1)%n)*n+col]
          +x[base+rr+(col+n-1)%n]+x[base+rr+(col+1)%n];
}
void parameter_check(const double* p,double Tc,int q){
    finite_array(p,8);
    if(!(Tc>0.) || !std::isfinite(Tc) || (q!=1 && q!=2) || p[4]<=0. || p[5]<=0. || p[6]<=0.)
        throw std::invalid_argument("invalid Tc/q/stable parameters");
}
void coefficients(const double* p,const double* T,int B,double Tc,int q,
                  std::vector<double>& a,std::vector<double>& b,std::vector<double>& c,std::vector<double>& k,
                  std::vector<double>* mobility=nullptr){
    parameter_check(p,Tc,q);finite_array(T,B);
    const double qq=static_cast<double>(q*q);
    for(int j=0;j<B;++j){
        if(T[j]<=0.)throw std::invalid_argument("temperature must be positive");
        const double r=Tc/T[j],u=r-1.;
        a[j]=(p[0]+p[1]*u+p[2]*u*u)/qq;b[j]=p[3]/qq;c[j]=p[4]/qq;k[j]=p[5]*r;
        if(!std::isfinite(a[j]) || !std::isfinite(k[j]))throw std::overflow_error("coefficient overflow");
        if(mobility){
            (*mobility)[j]=p[6]*std::exp(p[7]*u)*qq;
            if(!std::isfinite((*mobility)[j]) || (*mobility)[j]<=0.)throw std::overflow_error("mobility overflow/underflow");
        }
    }
}
// Same-color sites have no common edge. In-place traversal therefore equals a
// simultaneous conditional update for that color, with independent noises.
void sweep(double* x,int B,int n,const double* a,const double* b,const double* c,const double* k,
           const double* dt,Engine* engine,const double* normals,const double* uniforms,
           uint64_t& accepted,uint64_t& invalid){
    const size_t side2=static_cast<size_t>(n)*n,N=static_cast<size_t>(B)*side2;
    for(int color=0;color<2;++color){
        for(int j=0;j<B;++j){
            const double h=dt[j],sigma=std::sqrt(2.*h);
            const size_t base=static_cast<size_t>(j)*side2;
            for(int r=0;r<n;++r)for(int col=(color-r%2+2)%2;col<n;col+=2){
                const size_t idx=base+static_cast<size_t>(r)*n+col;
                const double z=engine?engine->normal():normals[static_cast<size_t>(color)*N+idx];
                const double u=engine?engine->uniform():uniforms[static_cast<size_t>(color)*N+idx];
                if(!std::isfinite(z) || !(u>0. && u<1.))throw std::invalid_argument("normal/uniform input invalid");
                const double old=x[idx],nbr=neighbor_sum(x,base,r,col,n),f=force(old,nbr,a[j],b[j],c[j],k[j]);
                if(!std::isfinite(old) || !std::isfinite(f))throw std::overflow_error("nonfinite current state/force");
                const double noise=sigma*z,y=old+h*f+noise;
                const double fy=force(y,nbr,a[j],b[j],c[j],k[j]);
                const double reverse=y+h*fy;
                const double delta=pot(y,a[j],b[j],c[j])-pot(old,a[j],b[j],c[j])+k[j]*(2.*(y*y-old*old)-(y-old)*nbr);
                const double ratio=-delta-((old-reverse)*(old-reverse)-noise*noise)/(4.*h);
                if(!std::isfinite(y) || !std::isfinite(fy) || !std::isfinite(delta) || !std::isfinite(ratio)){
                    ++invalid;continue; // explicitly reported rejected overflow; wrapper raises
                }
                if(std::log(u)<std::min(0.,ratio)){x[idx]=y;++accepted;}
            }
        }
    }
}
}

extern "C" {
const char* phi6_backend_version() noexcept {return "phi6-cpu-v1-f64-mt19937_64-boxmuller";}
void* phi6_create(uint64_t seed,char* err,size_t len) noexcept {
    try{return new Engine(seed);}catch(const std::exception& e){error_text(err,len,e.what());}
    catch(...){error_text(err,len,"unknown create exception");}return nullptr;
}
void phi6_destroy(void* ptr) noexcept {delete static_cast<Engine*>(ptr);}
// params: a0,a1,a2,b,c6,kappa,gamma0,g1. energy[B], force_out[B*n*n].
int phi6_energy_force(const double* x,int B,int n,const double* params,const double* T,double Tc,int q,
                      double* energy,double* force_out,char* err,size_t len) noexcept {
    try{
        const size_t N=geometry(B,n);finite_array(x,N);
        if(!energy || !force_out)throw std::invalid_argument("null output");
        std::vector<double>a(B),b(B),c(B),k(B);coefficients(params,T,B,Tc,q,a,b,c,k);
        for(int j=0;j<B;++j){
            double E=0.;const size_t base=static_cast<size_t>(j)*n*n;
            for(int r=0;r<n;++r)for(int col=0;col<n;++col){
                const size_t i=base+static_cast<size_t>(r)*n+col;const double v=x[i];
                const double dr=v-x[base+static_cast<size_t>((r+1)%n)*n+col];
                const double dc=v-x[base+static_cast<size_t>(r)*n+(col+1)%n];
                E+=pot(v,a[j],b[j],c[j])+k[j]*(dr*dr+dc*dc)/2.;
                force_out[i]=force(v,neighbor_sum(x,base,r,col,n),a[j],b[j],c[j],k[j]);
                if(!std::isfinite(force_out[i]))throw std::overflow_error("force overflow");
            }
            if(!std::isfinite(E))throw std::overflow_error("energy overflow");energy[j]=E;
        }
        return 0;
    }catch(const std::exception& e){error_text(err,len,e.what());}catch(...){error_text(err,len,"unknown energy exception");}return -1;
}
// Diagnostics API: a,b,c,k,dt each length B; normal/uniform each [2,B,n,n].
int phi6_sweep_given(double* x,int B,int n,const double* a,const double* b,const double* c,const double* k,
                     const double* dt,const double* normals,const double* uniforms,uint64_t* accepted,uint64_t* invalid,
                     char* err,size_t len) noexcept {
    try{
        const size_t N=geometry(B,n);finite_array(x,N);
        if(!normals || !uniforms || !accepted || !invalid)throw std::invalid_argument("null diagnostic argument");
        finite_array(a,B);finite_array(b,B);finite_array(c,B);finite_array(k,B);finite_array(dt,B);
        for(int j=0;j<B;++j)if(dt[j]<=0.)throw std::invalid_argument("nonpositive dt");
        *accepted=0;*invalid=0;sweep(x,B,n,a,b,c,k,dt,nullptr,normals,uniforms,*accepted,*invalid);return 0;
    }catch(const std::exception& e){error_text(err,len,e.what());}catch(...){error_text(err,len,"unknown sweep exception");}return -1;
}
// One physical 2-sweep block. dt_out is gamma(T)/n (coarse mobility clock).
// Physical step = 2/n sweeps for every chain; fine lattice MALA step=q^2*dt_out.
int phi6_advance(void* ptr,double* x,int B,int n,const double* params,const double* T,double Tc,double hcap,int q,int max_substeps,
                 int* n_out,double* dt_out,double* acceptance,uint64_t* invalid,char* err,size_t len) noexcept {
    try{
        const size_t N=geometry(B,n);finite_array(x,N);
        if(!ptr || !n_out || !dt_out || !acceptance || !invalid)throw std::invalid_argument("null advance argument");
        if(!std::isfinite(hcap) || hcap<=0. || max_substeps<1)throw std::invalid_argument("invalid h/cost cap");
        std::vector<double>a(B),b(B),c(B),k(B),gamma(B),dt(B);
        coefficients(params,T,B,Tc,q,a,b,c,k,&gamma);
        const double proposed=std::max(1.,std::ceil(*std::max_element(gamma.begin(),gamma.end())/hcap-1e-7));
        if(!std::isfinite(proposed) || proposed>max_substeps)throw std::runtime_error("substep cost cap exceeded");
        const int steps=static_cast<int>(proposed);*n_out=steps;
        for(int j=0;j<B;++j){dt[j]=gamma[j]/steps;dt_out[j]=dt[j]/(q*q);}
        uint64_t accepted=0;*invalid=0;
        for(int i=0;i<steps;++i)sweep(x,B,n,a.data(),b.data(),c.data(),k.data(),dt.data(),static_cast<Engine*>(ptr),nullptr,nullptr,accepted,*invalid);
        *acceptance=static_cast<double>(accepted)/(static_cast<double>(N)*steps);return 0;
    }catch(const std::exception& e){error_text(err,len,e.what());}catch(...){error_text(err,len,"unknown advance exception");}return -1;
}
}
