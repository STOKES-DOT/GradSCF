// JAX owns every device buffer, including the two shell-pair bound tables.
#include <cmath>
#include <exception>
#include <limits>
#include <optional>

#include "libintx_jk.h"
#include "xla/ffi/api/ffi.h"

extern "C" __attribute__((visibility("default"))) int GradSCFCudaPluginABI() { return 1; }

namespace ffi = xla::ffi;

namespace {
using Vector = ffi::BufferR1<ffi::F64>;
using Matrix = ffi::BufferR2<ffi::S32>;
using Batch = ffi::BufferR3<ffi::F64>;
constexpr int64_t max_int = std::numeric_limits<int>::max();

bool valid_basis(Matrix ao, Vector env, int max_l) {
  const int64_t n=ao.dimensions()[0];
  return max_l>=0 && max_l<=4 && n>0 && n<=65535 && ao.dimensions()[1]==8 &&
         env.dimensions()[0]>=20 && env.dimensions()[0]<=max_int;
}

template<class Fn>
ffi::Error launch(Fn fn) {
  try {
    const auto status=fn();
    if (status!=cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
  } catch (const std::exception& ex) {
    return ffi::Error::Internal(ex.what());
  }
}

ffi::Error Schwarz(cudaStream_t stream, Matrix ao, Vector env,
    ffi::BufferR1<ffi::S32> offsets, Matrix indices, ffi::BufferR2<ffi::F64> coefficients,
    Batch reference, ffi::ResultBufferR3<ffi::F64> output, int32_t max_l) {
  const int64_t shells=offsets.dimensions()[0]-1;
  const auto idx=indices.dimensions(), out=output->dimensions(), ref=reference.dimensions();
  if (!valid_basis(ao,env,max_l) || shells<1 || shells>ao.dimensions()[0] ||
      idx[0]<shells || idx[0]>ao.dimensions()[0] || idx[1]<1 || idx[1]>15 ||
      coefficients.dimensions()[0]!=idx[0] || coefficients.dimensions()[1]!=idx[1] ||
      ref[0]>max_int || ref[1]!=idx[0] || ref[2]!=idx[0] ||
      out[0]!=shells || out[1]!=shells || (out[2]!=2 && out[2]!=3))
    return ffi::Error::InvalidArgument("Invalid CUDA Schwarz table shape");
  return launch([&] {
    return gradscf::libintx_ffi::LaunchSchwarz(stream,ao.typed_data(),env.typed_data(),
        offsets.typed_data(),indices.typed_data(),coefficients.typed_data(),reference.typed_data(),
        ao.dimensions()[0],env.dimensions()[0],shells,idx[0],idx[1],ref[0],max_l,output->typed_data(),out[2]==3);
  });
}

template<bool Project>
ffi::Error RI(cudaStream_t stream, Matrix ao, Matrix indices, ffi::BufferR1<ffi::S32> order,
    ffi::BufferR2<ffi::F64> projection,
    Vector env, ffi::Buffer<ffi::F64> vector, std::optional<Vector> tangent,
    std::optional<ffi::Buffer<ffi::F64>> projected,
    ffi::ResultBuffer<ffi::F64> result,
    int32_t n, int32_t max_l, int32_t derivative, int32_t transpose) {
  const auto idx=indices.dimensions(), coef=projection.dimensions();
  const int64_t m=idx[0]-n;
  const int64_t rows=n ? n:m;
  const bool second=tangent && tangent->element_count();
  if (!valid_basis(ao,env,max_l) || n<0 || m<1 || idx[0]>ao.dimensions()[0] ||
      idx[1]<1 || idx[1]>15 || idx[0]!=coef[0] || idx[1]!=coef[1] ||
      (order.element_count() && order.dimensions()[0]!=rows*(rows+1)/2) ||
      derivative<0 || derivative>6 || (derivative>=5 && (!projected || transpose==1)) ||
      transpose<0 || transpose>(projected ? 2:1) ||
      (projected && (!Project || derivative<3)) ||
      (transpose && !derivative && !Project) || ((derivative==1 || derivative==2) && !n) ||
      (derivative==4 || derivative==6)!=second ||
      (second && derivative==4 && tangent->element_count()!=env.element_count()))
    return ffi::Error::InvalidArgument("Invalid CUDA RI basis or derivative mode");
  const auto v=vector.dimensions(), out=result->dimensions();
  const auto shape=transpose ? v:out;
  const auto operand=transpose ? out:v;
  int columns=0;
  if constexpr (Project) {
    // For derivatives, vector carries the geometry direction (or the
    // projected cotangent). The extra operand carries C or its dual.
    const auto input=projected ? projected->dimensions():v;
    const auto panel=transpose==0 ? out:(transpose==1 ? input:v);
    const auto coeff=transpose==1 ? out:input;
    const auto direction=transpose==2 ? out:v;
    if (!n || (derivative && !projected) || panel.size()!=3 || panel[0]!=m || panel[2]!=n ||
        panel[1]<1 || panel[1]>max_int || coeff.size()!=2 || coeff[0]!=n || coeff[1]!=panel[1] ||
        (projected && (direction.size()!=1 ||
         direction[0]!=env.dimensions()[0]+(derivative>=5 ? n*panel[1]:0))) ||
        (derivative==6 && tangent->dimensions()[0]!=direction[0]))
      return ffi::Error::InvalidArgument("Invalid CUDA RI projection operands");
    columns=panel[1];
  } else if (shape.size()!=2 || shape[0]!=m || shape[1]!=(n ? int64_t(n)*(n+1)/2:m) ||
      operand.size()!=1 || operand[0]!=(derivative ? env.dimensions()[0]:0))
    return ffi::Error::InvalidArgument("Invalid CUDA RI operands");
  return launch([&] {
    return gradscf::libintx_ffi::LaunchRI(stream,ao.typed_data(),indices.typed_data(),
        order.element_count() ? order.typed_data():nullptr,
        projection.typed_data(),env.typed_data(),vector.typed_data(),result->typed_data(),
        ao.dimensions()[0],env.dimensions()[0],idx[1],n,m,max_l,derivative,transpose,columns,
        second ? tangent->typed_data():nullptr,projected ? projected->typed_data():nullptr);
  });
}

ffi::Error Slab(cudaStream_t stream, Matrix ao, Matrix pairs, Vector env,
    ffi::BufferR1<ffi::S32> window, Vector tangent, ffi::Buffer<ffi::F64> vector,
    ffi::ResultBuffer<ffi::F64> output, ffi::ResultBufferR1<ffi::F64> cache,
    int32_t transpose, int32_t max_l) {
  const int64_t n=ao.dimensions()[0], ne=env.dimensions()[0];
  const auto v=vector.dimensions(), out=output->dimensions();
  const auto shape=transpose ? v:out;
  if (!valid_basis(ao,env,max_l) || (transpose!=0 && transpose!=1) ||
      pairs.dimensions()[0]!=n*(n+1)/2 || pairs.dimensions()[1]!=3 ||
      window.dimensions()[0]!=16 || shape.size()!=4 ||
      (tangent.element_count() && tangent.element_count()!=env.element_count()) ||
      (transpose ? (out.size()!=1 || out[0]!=ne)
                 : (v.size()!=1 || (v[0]!=ne && (v[0]!=0 || tangent.element_count())))))
    return ffi::Error::InvalidArgument("Invalid CUDA ERI slab operands");
  return launch([&] {
    return gradscf::libintx_ffi::LaunchSlab(stream,ao.typed_data(),pairs.typed_data(),
        env.typed_data(),window.typed_data(),tangent.element_count() ? tangent.typed_data():nullptr,
        vector.element_count() ? vector.typed_data():nullptr,transpose,n,ne,max_l,shape.begin(),
        output->typed_data(),cache->typed_data(),cache->size_bytes());
  });
}

template<bool Basis, bool Range=false>
ffi::Error JK(cudaStream_t stream, Matrix ao, Matrix pairs, Vector env,
    Batch density, Batch bounds, Vector tangent, ffi::Buffer<ffi::F64> vector,
    std::optional<ffi::BufferR1<ffi::S32>> limits,
    ffi::ResultBuffer<ffi::F64> output, ffi::ResultBufferR1<ffi::F64> cache,
    int32_t with_j, int32_t with_k,
    int32_t transpose, int32_t max_l, double cutoff) {
  if ((with_j!=0 && with_j!=1) || (with_k!=0 && with_k!=1) ||
      !(with_j || with_k) || !std::isfinite(cutoff) || cutoff<0. ||
      (Basis ? (transpose<3 || transpose>6 || tangent.element_count() || cache->element_count())
             : (transpose<0 || transpose>2)))
    return ffi::Error::InvalidArgument("Invalid CUDA J/K flags or cutoff");
  const int64_t n=ao.dimensions()[0], nb=density.dimensions()[0], ne=env.dimensions()[0];
  const auto b=bounds.dimensions(), v=vector.dimensions(), out=output->dimensions();
  // Legacy limits follow the count in the padded pair table. Large plans
  // pass a separate limit vector, empty for an unscreened traversal.
  const int64_t count=n*(n+1)/2;
  const bool large=limits.has_value();
  const bool padded=!large && cutoff>0. && pairs.dimensions()[0]==count+1+(count+2)/3;
  const bool compact=padded || (cutoff>0. && pairs.dimensions()[0]==count+1);
  if (!valid_basis(ao,env,max_l) || nb<1 || nb>max_int ||
      density.dimensions()[1]!=n || density.dimensions()[2]!=n ||
      (large && (limits->dimensions()[0]!=(cutoff>0. ? count:0) || (cutoff>0. && !compact))) ||
      (!compact && pairs.dimensions()[0]!=count) || pairs.dimensions()[1]!=3 ||
      (cutoff>0.)!=(b[0]>0) || b[0]>n || b[0]!=b[1] || b[2]!=2 ||
      (!Range && tangent.element_count()!=0 && tangent.element_count()!=env.element_count()))
    return ffi::Error::InvalidArgument("Invalid CUDA J/K operands");
  const int nops=with_j+with_k;
  using gradscf::libintx_ffi::JKMode;
  const auto mode=static_cast<JKMode>(transpose);
  const bool density_pull=mode==JKMode::DensityPull;
  const bool pull=mode==JKMode::GeometryPull || mode==JKMode::CoefficientPull || mode==JKMode::ExponentPull;
  if constexpr (Range) {
    // The range target uses the last two arguments for (sr,lr-sr)
    // and independently screened erf bounds. Geometry has its own target.
    if (nops!=2 || pull || tangent.element_count()!=2 ||
        v.size()!=3 || v[0]!=b[0] || v[1]!=b[1] || v[2]!=2 ||
        (density_pull ? (nb%2 || out.size()!=3 || out[0]!=nb/2 || out[1]!=n || out[2]!=n)
                      : (out.size()!=4 || out[0]!=2 || out[1]!=nb || out[2]!=n || out[3]!=n)))
      return ffi::Error::InvalidArgument("Invalid fused CUDA J/K operands");
  } else if (density_pull) {
    if (nops!=2 || nb%2 || tangent.element_count() || v.size()!=1 || v[0]!=0 ||
        out.size()!=3 || out[0]!=nb/2 || out[1]!=n || out[2]!=n)
      return ffi::Error::InvalidArgument("Invalid CUDA J/K density pullback shape");
  } else if (pull) {
    if (v.size()!=5 || v[0]<1 || v[0]>(Basis ? 1 : 8) || v[1]!=nops || v[2]!=nb || v[3]!=n || v[4]!=n ||
        out.size()!=2 || out[0]!=v[0] || out[1]!=ne)
      return ffi::Error::InvalidArgument("Invalid CUDA J/K VJP shape");
  } else if (v.size()!=1 || (v[0]!=ne && (v[0]!=0 || tangent.element_count() || Basis)) ||
             out.size()!=4 || out[0]!=nops || out[1]!=nb || out[2]!=n || out[3]!=n) {
    return ffi::Error::InvalidArgument("Invalid CUDA J/K value or JVP shape");
  }
  return launch([&] {
    return gradscf::libintx_ffi::LaunchJK(stream,ao.typed_data(),pairs.typed_data(),env.typed_data(),
        density.typed_data(),cutoff>0. ? bounds.typed_data():nullptr,b[0],cutoff,
        !Range && tangent.element_count() ? tangent.typed_data():nullptr,
        !Range && vector.element_count() ? vector.typed_data():nullptr,mode,n,ne,density_pull ? nb/2:nb,
        pull ? v[0]:1,max_l,with_j,with_k,output->typed_data(),
        cache->typed_data(),cache->size_bytes(),compact ? pairs.typed_data()+3*count:nullptr,
        padded ? pairs.typed_data()+3*(count+1) : (large && cutoff>0. ? limits->typed_data():nullptr),
        large,
        Range ? tangent.typed_data():nullptr,Range && cutoff>0. ? vector.typed_data():nullptr);
  });
}
}  // namespace

static auto ri_binding() {
  return ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
      .Arg<Matrix>().Arg<Matrix>().Arg<ffi::BufferR1<ffi::S32>>().Arg<ffi::BufferR2<ffi::F64>>()
      .Arg<Vector>().Arg<ffi::Buffer<ffi::F64>>().OptionalArg<Vector>()
      .OptionalArg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>()
      .Attr<int32_t>("n").Attr<int32_t>("max_l").Attr<int32_t>("derivative").Attr<int32_t>("transpose");
}
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFLibintXRICUDA(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFLibintXRICUDA, RI<false>, ri_binding());
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFLibintXRIGeometryCUDA(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFLibintXRIGeometryCUDA, RI<false>, ri_binding());
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFLibintXRIProjectCUDA(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFLibintXRIProjectCUDA, RI<true>, ri_binding());
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFLibintXRIProjectGeometryCUDA(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFLibintXRIProjectGeometryCUDA, RI<true>, ri_binding());

extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFLibintXSlabCUDA(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFLibintXSlabCUDA, Slab,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
      .Arg<Matrix>().Arg<Matrix>().Arg<Vector>().Arg<ffi::BufferR1<ffi::S32>>()
      .Arg<Vector>().Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>().Ret<Vector>()
      .Attr<int32_t>("transpose").Attr<int32_t>("max_l"));

extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFLibintXSchwarzCUDA(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFLibintXSchwarzCUDA, Schwarz,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
      .Arg<Matrix>().Arg<Vector>().Arg<ffi::BufferR1<ffi::S32>>()
      .Arg<Matrix>().Arg<ffi::BufferR2<ffi::F64>>().Arg<Batch>()
      .Ret<Batch>().Attr<int32_t>("max_l"));

static auto jk_binding() {
  return ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
      .Arg<Matrix>().Arg<Matrix>().Arg<Vector>().Arg<Batch>().Arg<Batch>()
      .Arg<Vector>().Arg<ffi::Buffer<ffi::F64>>().OptionalArg<ffi::BufferR1<ffi::S32>>()
      .Ret<ffi::Buffer<ffi::F64>>().Ret<Vector>()
      .Attr<int32_t>("with_j").Attr<int32_t>("with_k").Attr<int32_t>("transpose")
      .Attr<int32_t>("max_l").Attr<double>("cutoff");
}
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFLibintXJKCUDAV4(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFLibintXJKCUDAV4, JK<false>, jk_binding());
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFLibintXJKRSHCUDA(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFLibintXJKRSHCUDA, (JK<false,true>), jk_binding());
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFLibintXJKBasisCUDA(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFLibintXJKBasisCUDA, JK<true>, jk_binding());
