// Analytic derivatives of the Coulomb metric and packed three-center rows.
// Translation invariance eliminates explicit auxiliary-center derivative calls.
#include "coulomb_shells.h"
#include "parallel.h"

namespace {
using Real = ffi::Buffer<ffi::F64>;

template<bool pull>
void contract(IntegralTables& t,int cart,int split,int layout,const double* direction,
              const double* vector,double* out,int first,int last,
              const double* operand=nullptr,size_t width=0,bool transpose=false) {
  const int n=t.ao[split],m=t.n-n;
  const size_t pairs=size_t(n)*(n+1)/2;
  const int components=direction ? 9:3;
  std::vector<double> data,swapped,mixed,cache;
  auto dim=[&](int i) { return t.ao[i+1]-t.ao[i]; };
  auto add=[&](size_t index,int a,int b,double value) {
    if constexpr (pull) {
      const double v=vector[index]*value;
      out[a]+=v;
      out[b]-=v;
    } else out[index]+=value*(vector[a]-vector[b]);
  };
  // One spatial derivative contributes a minus sign at the Gaussian center.
  auto derivative=[&](const std::vector<double>& block,size_t size,size_t at,
                      int x,int i,int k) {
    if (!direction) return -block[x*size+at];
    double value=0.;
    for (int y=0;y<3;++y)
      value+=block[(3*x+y)*size+at]*(direction[i+y]-direction[k+y]);
    return value;
  };
  if (layout==2) {
    Intor op=direction ? (cart ? int2c2e_ipip1_cart:int2c2e_ipip1_sph)
                       : (cart ? int2c2e_ip1_cart:int2c2e_ip1_sph);
    // Two functions on one shell always move together.
    for (int i=std::max(first,split);i<last;++i) for (int j=split;j<i;++j) {
      int shells[]={i,j};
      const int a=t.coord_ptr(i),b=t.coord_ptr(j);
      const size_t size=size_t(dim(i))*dim(j);
      t.shell(op,shells,components*size,data,cache,2);
      for (int q=0;q<dim(j);++q) for (int p=0;p<dim(i);++p) {
        const size_t u=t.ao[i]+p-n,v=t.ao[j]+q-n;
        for (int x=0;x<3;++x) {
          const double d=derivative(data,size,size_t(q)*dim(i)+p,x,a,b);
          add(u*m+v,a+x,b+x,d);
          add(v*m+u,a+x,b+x,d);
        }
      }
    }
    return;
  }

  // Work in the relative variables A-C, B-C. Each triangle entry is
  // contracted once, including when A and B belong to the same shell.
  Intor op=direction ? (cart ? int3c2e_ipip1_cart:int3c2e_ipip1_sph)
                     : (cart ? int3c2e_ip1_cart:int3c2e_ip1_sph);
  Intor cross=cart ? int3c2e_ipvip1_cart:int3c2e_ipvip1_sph;
  for (int i=first;i<std::min(last,split);++i) for (int j=0;j<=i;++j)
    for (int k=split;k<t.nbas;++k) {
      int ij[]={i,j,k},ji[]={j,i,k};
      const int a=t.coord_ptr(i),b=t.coord_ptr(j),c=t.coord_ptr(k);
      const int di=dim(i),dj=dim(j),dk=dim(k);
      const size_t size=size_t(di)*dj*dk;
      t.shell(op,ij,components*size,data,cache,3);
      if (i!=j) t.shell(op,ji,components*size,swapped,cache,3);
      if (direction) t.shell(cross,ij,9*size,mixed,cache,3);
      for (int r=0;r<dk;++r) for (int q=0;q<dj;++q) for (int p=0;p<di;++p) {
        if (i==j && p<q) continue;
        const size_t u=(size_t(r)*dj+q)*di+p,v=(size_t(r)*di+p)*dj+q;
        const size_t aux=t.ao[k]+r-n,mu=t.ao[i]+p,nu=t.ao[j]+q;
        const size_t index=aux*pairs+pair_index(mu,nu);
        // The projected kernel consumes both images of an AO pair once.
        // For a geometry pullback form its scalar weight before contraction.
        double weight=0.,dot=0.;
        if constexpr (pull) {
          for (size_t l=0;l<width;++l) {
            const size_t row=(aux*width+l)*n;
            weight+=operand[mu*width+l]*vector[row+nu];
            if (mu!=nu) weight+=operand[nu*width+l]*vector[row+mu];
          }
        }
        for (int x=0;x<3;++x) {
          double da=derivative(data,size,u,x,a,c);
          double db=derivative(i==j ? data:swapped,size,v,x,b,c);
          if (direction) for (int y=0;y<3;++y) {
            da+=mixed[(3*x+y)*size+u]*(direction[b+y]-direction[c+y]);
            db+=mixed[(3*y+x)*size+u]*(direction[a+y]-direction[c+y]);
          }
          if (!width) {
            add(index,a+x,c+x,da);
            add(index,b+x,c+x,db);
          } else if constexpr (pull) {
            out[a+x]+=weight*da;
            out[b+x]+=weight*db;
            out[c+x]-=weight*(da+db);
          } else dot+=da*(vector[a+x]-vector[c+x])+db*(vector[b+x]-vector[c+x]);
        }
        if constexpr (!pull) {
          for (size_t l=0;l<width;++l) {
            const size_t row=(aux*width+l)*n;
            if (transpose) {
              out[mu*width+l]+=dot*operand[row+nu];
              if (mu!=nu) out[nu*width+l]+=dot*operand[row+mu];
            } else {
              out[row+nu]+=dot*operand[mu*width+l];
              if (mu!=nu) out[row+mu]+=dot*operand[nu*width+l];
            }
          }
        }
      }
    }
}

ffi::Error geometry(ffi::BufferR2<ffi::S32> atoms,ffi::BufferR2<ffi::S32> basis,
                    ffi::BufferR1<ffi::F64> env,ffi::BufferR1<ffi::F64> direction,
                    Real vector,ffi::ResultBuffer<ffi::F64> result,
                    int32_t layout,int32_t cart,int32_t split,int32_t pull) {
  try {
    IntegralTables t(atoms,basis,env,4,cart,true);
    if (split<1 || split>=t.nbas || (layout!=2 && layout!=3) || (pull!=0 && pull!=1))
      throw std::invalid_argument("Invalid RI geometry layout or shell split");
    const int64_t n=t.ao[split],m=t.n-n;
    const auto shape=pull ? vector.dimensions():result->dimensions();
    const auto coords=pull ? result->dimensions():vector.dimensions();
    if (shape.size()!=2 || shape[0]!=m || shape[1]!=(layout==2 ? m:n*(n+1)/2) ||
        coords.size()!=1 || coords[0]!=t.env.size() ||
        (direction.element_count() && direction.element_count()!=t.env.size()))
      throw std::invalid_argument("Invalid RI geometry operands");
    const double* u=direction.element_count() ? direction.typed_data():nullptr;
    const double* weights=vector.typed_data();
    double* out=result->typed_data();
    std::fill(out,out+result->element_count(),0.);
    if (pull) {
      parallel_shell_vjp(t,out,[&](auto& local,double* adj,int first,int last) {
        contract<true>(local,cart,split,layout,u,weights,adj,first,last);
      });
    } else contract<false>(t,cart,split,layout,u,weights,out,0,t.nbas);
    return ffi::Error::Success();
  } catch (const std::exception& e) { return ffi::Error::Internal(e.what()); }
}

// mode 0 projects a directional derivative, mode 1 transposes the MO
// coefficients and mode 2 transposes the coordinate direction.
ffi::Error projected_geometry(ffi::BufferR2<ffi::S32> atoms,ffi::BufferR2<ffi::S32> basis,
                    ffi::BufferR1<ffi::F64> env,Real operand,Real vector,
                    ffi::BufferR1<ffi::F64> direction,ffi::ResultBuffer<ffi::F64> result,
                    int32_t cart,int32_t split,int32_t mode) {
  try {
    IntegralTables t(atoms,basis,env,4,cart,true);
    if (split<1 || split>=t.nbas || mode<0 || mode>2)
      throw std::invalid_argument("Invalid projected RI geometry mode or shell split");
    const int64_t n=t.ao[split],m=t.n-n;
    const auto coeff=mode==1 ? result->dimensions():operand.dimensions();
    const auto panel=mode==0 ? result->dimensions():mode==1 ? operand.dimensions():vector.dimensions();
    const auto coords=mode==2 ? result->dimensions():vector.dimensions();
    if (coeff.size()!=2 || coeff[0]!=n || coeff[1]<1 ||
        panel.size()!=3 || panel[0]!=m || panel[1]!=coeff[1] || panel[2]!=n ||
        coords.size()!=1 || coords[0]!=t.env.size() ||
        (direction.element_count() && direction.element_count()!=t.env.size()))
      throw std::invalid_argument("Invalid projected RI geometry operands");
    const double* u=direction.element_count() ? direction.typed_data():nullptr;
    double* out=result->typed_data();
    std::fill(out,out+result->element_count(),0.);
    if (mode==2) {
      parallel_shell_vjp(t,out,[&](auto& local,double* adj,int first,int last) {
        contract<true>(local,cart,split,3,u,vector.typed_data(),adj,first,last,
                       operand.typed_data(),coeff[1]);
      });
    } else contract<false>(t,cart,split,3,u,vector.typed_data(),out,0,split,
                           operand.typed_data(),coeff[1],mode==1);
    return ffi::Error::Success();
  } catch (const std::exception& e) { return ffi::Error::Internal(e.what()); }
}
}  // namespace

extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFRIGeometry(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFRIGeometry,geometry,
    ffi::Ffi::Bind().Arg<ffi::BufferR2<ffi::S32>>().Arg<ffi::BufferR2<ffi::S32>>()
      .Arg<ffi::BufferR1<ffi::F64>>().Arg<ffi::BufferR1<ffi::F64>>().Arg<Real>()
      .Ret<Real>().Attr<int32_t>("layout").Attr<int32_t>("cart")
      .Attr<int32_t>("split").Attr<int32_t>("pull"));

extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFRIProjectGeometry(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFRIProjectGeometry,projected_geometry,
    ffi::Ffi::Bind().Arg<ffi::BufferR2<ffi::S32>>().Arg<ffi::BufferR2<ffi::S32>>()
      .Arg<ffi::BufferR1<ffi::F64>>().Arg<Real>().Arg<Real>().Arg<ffi::BufferR1<ffi::F64>>()
      .Ret<Real>().Attr<int32_t>("cart").Attr<int32_t>("split").Attr<int32_t>("mode"));
