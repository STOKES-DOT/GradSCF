// Analytic coordinate products from libcint derivative kernels. No Python,
// PySCF bridge, numerical differences, or full coordinate Jacobian.
#include "eri_geometry_entries.h"
#include "parallel.h"

// Emit both orientations of a differentiated AO pair. Each charged
// nucleus supplies its own Rinv derivative. The derivative at the bra
// center has the opposite sign, so no second ipnuc evaluation is needed.
template<class Add>
static void one_electron_entries(IntegralTables& t,int op,int cart,int first,int last,Add add) {
  Intor ips_cart[]={int1e_ipovlp_cart,int1e_ipkin_cart,int1e_iprinv_cart,int1e_irp_cart};
  Intor ips_sph[]={int1e_ipovlp_sph,int1e_ipkin_sph,int1e_iprinv_sph,int1e_irp_sph};
  const int kind=op==5 ? 2 : op;
  const Intor ip=cart ? ips_cart[kind]:ips_sph[kind];
  const int components=op==3 ? 3 : 1;
  auto index=[&](int c,int i,int j) { return (size_t(c)*t.n+i)*t.n+j; };
  std::vector<double> block,cache;
  for (int i=first;i<last;++i) for (int j=0;j<t.nbas;++j) {
    int shells[]={i,j};
    const int di=t.ao[i+1]-t.ao[i],dj=t.ao[j+1]-t.ao[j];
    const size_t size=size_t(di)*dj;
    // irp differentiates the ket. All other kernels differentiate the bra.
    const int center=t.coord_ptr(op==3 ? j:i);
    for (int atom=0;atom<(op==2 ? t.natm : 1);++atom) {
      int origin=op==5 ? PTR_RINV_ORIG : -1;
      double factor=-1.;
      if (op==2) {
        factor=t.atm[atom*ATM_SLOTS+CHARGE_OF];
        if (factor==0.) continue;
        origin=t.atm[atom*ATM_SLOTS+PTR_COORD];
        for (int x=0;x<3;++x) t.env[PTR_RINV_ORIG+x]=t.env[origin+x];
      }
      t.shell(ip,shells,3*components*size,block,cache,2);
      for (int c=0;c<components;++c) for (int x=0;x<3;++x)
        for (int q=0;q<dj;++q) for (int p=0;p<di;++p) {
          const double v=factor*block[(c*3+x)*size+q*di+p];
          const int a=t.ao[i]+p,b=t.ao[j]+q;
          add(index(c,a,b),center+x,v);
          add(index(c,b,a),center+x,v);
          if (origin>=0) {
            add(index(c,a,b),origin+x,-v);
            add(index(c,b,a),origin+x,-v);
          }
        }
    }
    if (op==3) {
      t.shell(cart ? int1e_ovlp_cart : int1e_ovlp_sph,shells,size,block,cache,2);
      for (int c=0;c<3;++c) for (int q=0;q<dj;++q) for (int p=0;p<di;++p)
        add(index(c,t.ao[i]+p,t.ao[j]+q),PTR_COMMON_ORIG+c,-block[q*di+p]);
    }
  }
}

template<bool transpose>
static ffi::Error GeometryImpl(ffi::BufferR2<ffi::S32> atoms,
                           ffi::BufferR2<ffi::S32> basis,
                           ffi::BufferR1<ffi::F64> environment,
                           ffi::Buffer<ffi::F64> vector,
                           ffi::ResultBuffer<ffi::F64> result,
                           int32_t op, int32_t cart,
                           const int32_t* slice=nullptr,size_t count=0,bool padded=false,
                           int compact_layout=-1) {
  try {
    if (padded && count!=8) throw std::invalid_argument("ERI slab bounds must have eight endpoints");
    IntegralTables t(atoms,basis,environment,op,cart,true);
    ERIWindow window(t,slice,count,compact_layout);
    if (compact_layout>=0 && op!=4) throw std::invalid_argument("Packed geometry requires ERI");
    if (slice && op!=4) throw std::invalid_argument("shell_slice applies only to ERI");
    if (padded) {
      if constexpr (transpose) window.pad_to(vector); else window.pad_to(*result);
    }
    auto check_shape=[&](const ffi::Buffer<ffi::F64>& buffer) {
      if (padded) return;
      if (slice || compact_layout>=0) window.check_shape(buffer); else t.check_shape(buffer,op);
    };
    size_t targets=1;
    if constexpr (transpose) {
      if (op!=4) targets=t.check_one_electron_pull(vector,*result);
      else {
        check_shape(vector);
        if (result->dimensions().size()!=1 || result->element_count()!=t.env.size())
          throw std::invalid_argument("Invalid geometry VJP output shape");
      }
    } else {
      check_shape(*result);
      if (vector.dimensions().size()!=1 || vector.element_count()!=t.env.size())
        throw std::invalid_argument("Invalid geometry JVP direction shape");
      std::vector<bool> allowed(t.env.size(),false);
      for (int a=0; a<t.natm; ++a)
        for (int x=0; x<3; ++x) allowed[t.atm[a*ATM_SLOTS+PTR_COORD]+x]=true;
      if (op==3) for (int x=0; x<3; ++x) allowed[PTR_COMMON_ORIG+x]=true;
      if (op==5) for (int x=0; x<3; ++x) allowed[PTR_RINV_ORIG+x]=true;
      for (size_t i=0; i<t.env.size(); ++i)
        if (!allowed[i] && vector.typed_data()[i]!=0.)
          throw std::invalid_argument("Native JVP supports coordinates/origin only, not basis exponents/coefficients");
    }
    const double* input=vector.typed_data();
    for (size_t i=0; i<vector.element_count(); ++i)
      if (!std::isfinite(input[i])) throw std::invalid_argument("Derivative vector must be finite");
    double* output=result->typed_data();
    std::fill(output,output+result->element_count(),0.);
    auto add=[&](size_t integral_index, int env_index, double derivative) {
      if (integral_index==ERIWindow::outside) return;
      if constexpr (transpose) output[env_index]+=derivative*input[integral_index];
      else output[integral_index]+=derivative*input[env_index];
    };
    if (op==4) {
      if constexpr (transpose) {
        if (compact_layout>=0) {
          parallel_shell_vjp(t,output,[&](auto& local,double* out,int first,int last) {
            auto accumulate=[&](size_t index,int coordinate,double value) {
              if (index!=ERIWindow::outside) out[coordinate]+=value*input[index];
            };
            for_each_eri_geometry_entry(local,cart,accumulate,&window,first,last);
          });
        } else for_each_eri_geometry_entry(t,cart,add,slice ? &window : nullptr);
      } else for_each_eri_geometry_entry(t,cart,add,(slice || compact_layout>=0) ? &window : nullptr);
    } else if constexpr (transpose) {
      const size_t stride=vector.element_count()/targets;
      parallel_shell_vjp(t,output,[&](auto& local,double* out,int first,int last) {
        one_electron_entries(local,op,cart,first,last,[&](size_t index,int coordinate,double v) {
          for (size_t k=0;k<targets;++k)
            out[k*t.env.size()+coordinate]+=v*input[k*stride+index];
        });
      },targets);
    } else one_electron_entries(t,op,cart,0,t.nbas,add);
    return ffi::Error::Success();
  } catch (const std::invalid_argument& error) {
    return ffi::Error::InvalidArgument(error.what());
  } catch (const std::exception& error) {
    return ffi::Error::Internal(error.what());
  }
}

template<bool transpose>
static ffi::Error Geometry(ffi::BufferR2<ffi::S32> atoms,ffi::BufferR2<ffi::S32> basis,
                           ffi::BufferR1<ffi::F64> env,ffi::Buffer<ffi::F64> vector,
                           ffi::ResultBuffer<ffi::F64> result,int32_t op,int32_t cart) {
  return GeometryImpl<transpose>(atoms,basis,env,vector,result,op,cart);
}

template<bool transpose>
static ffi::Error ERISliceGeometry(ffi::BufferR2<ffi::S32> atoms,ffi::BufferR2<ffi::S32> basis,
                                   ffi::BufferR1<ffi::F64> env,ffi::Buffer<ffi::F64> vector,
                                   ffi::ResultBuffer<ffi::F64> result,int32_t op,int32_t cart,
                                   ffi::Span<const int32_t> slice) {
  return GeometryImpl<transpose>(atoms,basis,env,vector,result,op,cart,slice.begin(),slice.size());
}

template<bool transpose>
static ffi::Error ERISlabGeometry(ffi::BufferR2<ffi::S32> atoms,ffi::BufferR2<ffi::S32> basis,
                                  ffi::BufferR1<ffi::F64> env,ffi::Buffer<ffi::F64> vector,
                                  ffi::BufferR1<ffi::S32> bounds,
                                  ffi::ResultBuffer<ffi::F64> result,int32_t op,int32_t cart) {
  return GeometryImpl<transpose>(atoms,basis,env,vector,result,op,cart,
                                  bounds.typed_data(),bounds.element_count(),true);
}

template<bool transpose>
static ffi::Error ERICompactGeometry(ffi::BufferR2<ffi::S32> atoms,ffi::BufferR2<ffi::S32> basis,
                                     ffi::BufferR1<ffi::F64> env,ffi::Buffer<ffi::F64> vector,
                                     ffi::ResultBuffer<ffi::F64> result,int32_t op,int32_t cart,
                                     int32_t layout) {
  if (layout<0 || layout>1) return ffi::Error::InvalidArgument("Packed ERI layout must be 0 or 1");
  return GeometryImpl<transpose>(atoms,basis,env,vector,result,op,cart,nullptr,0,false,layout);
}

extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFGeometryJVP(XLA_FFI_CallFrame*);
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFGeometryVJP(XLA_FFI_CallFrame*);
#define GEOMETRY_BIND ffi::Ffi::Bind().Arg<ffi::BufferR2<ffi::S32>>() \
    .Arg<ffi::BufferR2<ffi::S32>>().Arg<ffi::BufferR1<ffi::F64>>() \
    .Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>() \
    .Attr<int32_t>("operator").Attr<int32_t>("cart")
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFGeometryJVP, Geometry<false>, GEOMETRY_BIND);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFGeometryVJP, Geometry<true>, GEOMETRY_BIND);
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFERICompactGeometryJVP(XLA_FFI_CallFrame*);
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFERICompactGeometryVJP(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFERICompactGeometryJVP, ERICompactGeometry<false>,
                              GEOMETRY_BIND.Attr<int32_t>("layout"));
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFERICompactGeometryVJP, ERICompactGeometry<true>,
                              GEOMETRY_BIND.Attr<int32_t>("layout"));
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFERISliceGeometryJVP(XLA_FFI_CallFrame*);
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFERISliceGeometryVJP(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFERISliceGeometryJVP, ERISliceGeometry<false>,
                              GEOMETRY_BIND.Attr<ffi::Span<const int32_t>>("shell_slice"));
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFERISliceGeometryVJP, ERISliceGeometry<true>,
                              GEOMETRY_BIND.Attr<ffi::Span<const int32_t>>("shell_slice"));
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFERISlabGeometryJVP(XLA_FFI_CallFrame*);
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFERISlabGeometryVJP(XLA_FFI_CallFrame*);
#define ERI_SLAB_GEOMETRY_BIND ffi::Ffi::Bind().Arg<ffi::BufferR2<ffi::S32>>() \
    .Arg<ffi::BufferR2<ffi::S32>>().Arg<ffi::BufferR1<ffi::F64>>() \
    .Arg<ffi::Buffer<ffi::F64>>().Arg<ffi::BufferR1<ffi::S32>>() \
    .Ret<ffi::Buffer<ffi::F64>>().Attr<int32_t>("operator").Attr<int32_t>("cart")
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFERISlabGeometryJVP, ERISlabGeometry<false>, ERI_SLAB_GEOMETRY_BIND);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFERISlabGeometryVJP, ERISlabGeometry<true>, ERI_SLAB_GEOMETRY_BIND);
