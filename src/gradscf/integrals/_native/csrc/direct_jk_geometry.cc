// Coordinate products of J/K, contracted before leaving each ERI shell block.
#include "eri_geometry_entries.h"
#include "geometry_contraction.h"
#include <atomic>
#include <memory>
#include <string>

// The wrapper splits larger sets of independent cotangents into these tiles.
// A density batch is contracted into each target, never across targets.
static constexpr int geometry_target_limit=8;

template<bool transpose,bool batched=false,class Output>
static void DirectJKGeometryCompute(ffi::BufferR2<ffi::S32> atoms,
    ffi::BufferR2<ffi::S32> basis,ffi::BufferR1<ffi::F64> environment,
    ffi::BufferR3<ffi::F64> density,ffi::BufferR1<ffi::F64> direction,
    ffi::Buffer<ffi::F64> vector,Output result,
    int32_t order,int32_t cart,int32_t with_j,int32_t with_k,
    int first_shell=0,int last_shell=-1,int first_task=0,int task_stride=1,
    const ERIQuartetScreen* screen=nullptr,
    const ERICanonicalQuartets* prepared_schedule=nullptr) {
    if ((order!=1 && order!=2) || (with_j!=0 && with_j!=1) ||
        (with_k!=0 && with_k!=1) || !(with_j || with_k))
      throw std::invalid_argument("Invalid direct J/K geometry product");
    IntegralTables t(atoms,basis,environment,4,cart,true);
    const int n=t.n,nb=density.dimensions()[0],nops=with_j+with_k;
    static_assert(!batched || transpose);
    constexpr int capacity=batched ? geometry_target_limit:1;
    const int targets=batched ? vector.dimensions()[0]:1;
    const size_t nn=size_t(n)*n;
    const size_t target_stride=size_t(nops)*nb*nn;
    if (density.dimensions()[1]!=n || density.dimensions()[2]!=n)
      throw std::invalid_argument("Direct J/K geometry density shape mismatch");
    auto check_jk=[&](const auto& buffer) {
      constexpr size_t start=batched ? 1:0;
      const auto dims=buffer.dimensions();
      if (dims.size()!=start+4 || dims[start]!=nops || dims[start+1]!=nb ||
          dims[start+2]!=n || dims[start+3]!=n)
        throw std::invalid_argument("Direct J/K geometry matrix shape mismatch");
    };
    auto check_finite=[](const auto& buffer) {
      for (size_t i=0;i<buffer.element_count();++i)
        if (!std::isfinite(buffer.typed_data()[i]))
          throw std::invalid_argument("Direct J/K geometry input must be finite");
    };
    std::vector<bool> allowed(t.env.size(),false);
    for (int atom=0;atom<t.natm;++atom) for (int axis=0;axis<3;++axis)
      allowed[t.atm[atom*ATM_SLOTS+PTR_COORD]+axis]=true;
    auto check_direction=[&](const auto& buffer) {
      if (buffer.dimensions().size()!=1 || buffer.element_count()!=t.env.size())
        throw std::invalid_argument("Direct J/K geometry direction shape mismatch");
      check_finite(buffer);
      bool active=false;
      for (size_t i=0;i<t.env.size();++i) if (buffer.typed_data()[i]!=0.) {
        if (!allowed[i])
          throw std::invalid_argument("Direct J/K geometry supports coordinates only, not basis exponents/coefficients");
        active=true;
      }
      return active;
    };
    check_finite(density);
    double* output=result->typed_data();
    std::fill(output,output+result->element_count(),0.);
    bool active=true;
    if constexpr (transpose) {
      check_jk(vector);check_finite(vector);
      if (result->dimensions().size()!=(batched ? 2:1) ||
          result->element_count()!=targets*t.env.size())
        throw std::invalid_argument("Direct J/K geometry adjoint shape mismatch");
      if (order==2) active=check_direction(direction);
    } else {
      check_jk(*result);
      active=check_direction(direction);
      if (order==2) active=check_direction(vector) && active;
    }
    // Numerical zero directions also arise from custom_root closure constants.
    // This shortcut is inside the native linear operation, not a nonlinear AD rule.
    if (!active) return;
    const double* dm=density.typed_data();
    const double* u=direction.typed_data();
    const double* input=vector.typed_data();
    // A JVP contracts derivative legs and Cartesian components into one
    // scalar per canonical AO quartet, then emits J/K once. A VJP uses the
    // transpose order: collect the density/cotangent product of all distinct
    // images once and reuse it across every derivative block.
    std::vector<double> block,cache,weights;
    for_each_eri_geometry_orbit(t,nullptr,[&](const ERIGeometryOrbit& orbit) {
      const size_t size=orbit.size;
      if (size>size_t(std::numeric_limits<int>::max())/(order==1 ? 3:9))
        throw std::invalid_argument("Derivative shell workspace exceeds int32 indexing");
      weights.assign(size*targets,0.);
      auto each_ao=[&](auto consume) {
        size_t pos=0;
        for (int s=0;s<orbit.dims[3];++s) for (int r=0;r<orbit.dims[2];++r)
          for (int q=0;q<orbit.dims[1];++q) for (int p=0;p<orbit.dims[0];++p)
            consume(pos++,std::array<int,4>{p,q,r,s});
      };
      auto contract=[&] {
        each_ao([&](size_t pos,const auto& ao) {
          std::array<int,4> g;
          for (int k=0;k<4;++k) g[k]=orbit.starts[k]+ao[k];
          for (const auto& perm:orbit.emissions) {
            const size_t a=g[perm[0]],b=g[perm[1]],c=g[perm[2]],d=g[perm[3]];
            for (int batch=0;batch<nb;++batch) {
              const size_t j=size_t(batch)*nn;
              const size_t k=size_t(with_j*nb+batch)*nn;
              if constexpr (transpose) {
                // Keep the target dimension contiguous inside the shell. The
                // density is identical for every target and read once here.
                const double dj=with_j ? dm[j+c*n+d]:0.;
                const double dk=with_k ? dm[j+b*n+d]:0.;
                for (int v=0;v<targets;++v) {
                  const double* cot=input+v*target_stride;
                  double& w=weights[pos*targets+v];
                  if (with_j) w+=cot[j+a*n+b]*dj;
                  if (with_k) w+=cot[k+a*n+c]*dk;
                }
              } else {
                if (with_j) output[j+a*n+b]+=weights[pos]*dm[j+c*n+d];
                if (with_k) output[k+a*n+c]+=weights[pos]*dm[j+b*n+d];
              }
            }
          }
        });
      };
      if constexpr (transpose) contract();

      // Apply one block's component weights or their transpose. The canonical
      // shell order can differ from libcint's order for each differentiated leg.
      auto apply=[&](const auto& mode,auto& components) {
        each_ao([&](size_t pos,const auto& ao) {
          const size_t local=orbit.kernel_index(ao,mode);
          for (size_t k=0;k<components.size();++k) {
            const double v=block[k*size+local];
            if constexpr (transpose) {
              for (int h=0;h<targets;++h) components[k][h]+=v*weights[pos*targets+h];
            } else weights[pos]+=v*components[k][0];
          }
        });
      };
      if (order==1) {
        eri_geometry_modes(orbit,eri_geometry_legs,[&](int* shells) {
          t.shell(cart ? int2e_ip1_cart:int2e_ip1_sph,shells,3*size,block,cache);
        },[&](const auto& mode) {
          const int a=t.coord_ptr(orbit.shells[mode[0]]);
          std::array<std::array<double,capacity>,3> components{};
          if constexpr (!transpose)
            for (int x=0;x<3;++x) components[x][0]=-u[a+x];
          apply(mode,components);
          if constexpr (transpose)
            for (int v=0;v<targets;++v) for (int x=0;x<3;++x)
              output[v*t.env.size()+a+x]-=components[x][v];
        });
      } else {
        eri_geometry_hessian_modes(orbit,cart,[&](Intor kernel,int* shells) {
          t.shell(kernel,shells,9*size,block,cache);
        },[&](int kind,const auto& mode) {
          const int a=t.coord_ptr(orbit.shells[mode[0]]);
          const int b=t.coord_ptr(orbit.shells[mode[kind]]);
          std::array<std::array<double,capacity>,9> components{};
          // Distinct leg pairs contribute both ordered coordinate slots,
          // including when the differentiated legs share the same atom.
          if constexpr (!transpose) {
            for (int x=0;x<3;++x) for (int y=0;y<3;++y)
              components[3*x+y][0]=u[a+x]*input[b+y]+(kind ? u[b+y]*input[a+x]:0.);
          }
          apply(mode,components);
          if constexpr (transpose) {
            for (int v=0;v<targets;++v) {
              double* gradient=output+v*t.env.size();
              for (int x=0;x<3;++x) for (int y=0;y<3;++y) {
                gradient[a+x]+=components[3*x+y][v]*u[b+y];
                if (kind) gradient[b+y]+=components[3*x+y][v]*u[a+x];
              }
            }
          }
        });
      }
      if constexpr (!transpose) contract();
    },first_shell,last_shell,first_task,task_stride,screen,prepared_schedule);
}

// Retain the original v1 ABI and serial behavior for existing binaries/callers.
template<bool transpose>
static ffi::Error DirectJKGeometry(ffi::BufferR2<ffi::S32> atoms,
    ffi::BufferR2<ffi::S32> basis,ffi::BufferR1<ffi::F64> environment,
    ffi::BufferR3<ffi::F64> density,ffi::BufferR1<ffi::F64> direction,
    ffi::Buffer<ffi::F64> vector,ffi::ResultBuffer<ffi::F64> result,
    int32_t order,int32_t cart,int32_t with_j,int32_t with_k) {
  try {
    DirectJKGeometryCompute<transpose>(atoms,basis,environment,density,direction,
        vector,result,order,cart,with_j,with_k);
    return ffi::Error::Success();
  } catch(const std::invalid_argument& error) {
    return ffi::Error::InvalidArgument(error.what());
  } catch(const std::exception& error) {
    return ffi::Error::Internal(error.what());
  }
}

// Workers share a canonical quartet schedule. VJPs reduce ENV vectors;
// JVP matrix replicas must fit the same quota as direct J/K values.
template<bool transpose,bool batched=false>
static ffi::Future ParallelDirectJKGeometryImpl(ffi::ThreadPool pool,
    ffi::BufferR2<ffi::S32> atoms,ffi::BufferR2<ffi::S32> basis,
    ffi::BufferR1<ffi::F64> environment,ffi::BufferR3<ffi::F64> density,
    ffi::BufferR1<ffi::F64> direction,ffi::Buffer<ffi::F64> vector,
    ffi::ResultBuffer<ffi::F64> result,int32_t order,int32_t cart,
    int32_t with_j,int32_t with_k,int32_t requested_workers,
    double cutoff=0.,const ffi::BufferR3<ffi::F64>* reference=nullptr,
    int64_t private_output_bytes=0) {
  ffi::Promise promise;
  ffi::Future future(promise);
  try {
    if ((with_j!=0 && with_j!=1) || (with_k!=0 && with_k!=1) || !(with_j || with_k))
      throw std::invalid_argument("Direct J/K geometry needs at least one operator");
    if (requested_workers<1)
      throw std::invalid_argument("Direct J/K geometry workers must be positive");
    if constexpr (batched) {
      const auto dims=vector.dimensions();
      if (dims.size()!=5 || dims[0]<1 || dims[0]>geometry_target_limit ||
          result->dimensions().size()!=2 || result->dimensions()[0]!=dims[0] ||
          result->dimensions()[1]!=environment.dimensions()[0])
        throw std::invalid_argument("Invalid direct J/K geometry adjoint batch");
    }
    std::shared_ptr<ERIQuartetScreen> screen;
    std::shared_ptr<const ERICanonicalQuartets> schedule;
    {
      IntegralTables t(atoms,basis,environment,4,cart,true);
      if (cutoff!=0. || reference) {
        // A zero-batch reference is the explicit basis-only screening sentinel.
        if (reference && (reference->dimensions()[1]!=t.n || reference->dimensions()[2]!=t.n))
          throw std::invalid_argument("Direct J/K screen reference shape mismatch");
        const auto* density_reference=reference && reference->dimensions()[0] ? reference:nullptr;
        screen=std::make_shared<ERIQuartetScreen>(t,cart,cutoff,with_j,with_k,density_reference);
      }
      schedule=std::make_shared<const ERICanonicalQuartets>(ERIWindow(t));
    }
    const int shells=basis.dimensions()[0];
    int workers=int(std::max<int64_t>(1,std::min<int64_t>(
        requested_workers,std::min<int64_t>(pool.num_threads(),shells))));
    const size_t size=result->element_count();
    if constexpr (!transpose) {
      if (private_output_bytes<0)
        throw std::invalid_argument("Direct J/K private workspace must be nonnegative");
      // Divide before multiplying. The workspace estimator reserves at most
      // two operators x eight real matrices per requested worker.
      const size_t batch=density.dimensions()[0];
      const size_t limit=size ? size_t(private_output_bytes)/sizeof(double)/size : 0;
      const size_t max_workers=batch ? size_t(workers)*16/batch/(with_j+with_k):0;
      workers=int(std::max<size_t>(1,std::min({size_t(workers),limit,max_workers})));
    }
    if (workers==1) {
      DirectJKGeometryCompute<transpose,batched>(atoms,basis,environment,density,direction,
          vector,result,order,cart,with_j,with_k,0,-1,0,1,screen.get(),schedule.get());
      promise.SetAvailable();
      return future;
    }
    auto partials=std::make_shared<std::vector<double>>(size_t(workers)*size);
    struct Failure {bool invalid=false;std::string message;};
    auto errors=std::make_shared<std::vector<Failure>>(workers);
    auto remaining=std::make_shared<std::atomic<int>>(workers);
    for (int worker=0;worker<workers;++worker) {
      auto task=[=]() mutable {
        try {
          struct LocalOutput {
            ffi::Buffer<ffi::F64> layout;
            double* data;
            auto dimensions() const {return layout.dimensions();}
            auto element_count() const {return layout.element_count();}
            double* typed_data() const {return data;}
          } local{*result,partials->data()+size_t(worker)*size};
          DirectJKGeometryCompute<transpose,batched>(atoms,basis,environment,density,direction,
              vector,&local,order,cart,with_j,with_k,
              0,-1,worker,workers,screen.get(),schedule.get());
        } catch(const std::invalid_argument& error) {
          (*errors)[worker]={true,error.what()};
        } catch(const std::exception& error) {
          (*errors)[worker]={false,error.what()};
        }
        if (remaining->fetch_sub(1,std::memory_order_acq_rel)==1) {
          for (const auto& error:*errors) if (!error.message.empty()) {
            promise.SetError(error.invalid ? ffi::Error::InvalidArgument(error.message)
                                           : ffi::Error::Internal(error.message));
            return;
          }
          double* output=result->typed_data();
          std::fill(output,output+size,0.);
          // Fixed partition/reduction order makes each worker count repeatable.
          for (int w=0;w<workers;++w)
            for (size_t i=0;i<size;++i) output[i]+=(*partials)[size_t(w)*size+i];
          promise.SetAvailable();
        }
      };
      pool.Schedule(std::move(task));
    }
  } catch(const std::invalid_argument& error) {
    promise.SetError(ffi::Error::InvalidArgument(error.what()));
  } catch(const std::exception& error) {
    promise.SetError(ffi::Error::Internal(error.what()));
  }
  return future;
}

static ffi::Future ParallelDirectJKGeometryVJP(ffi::ThreadPool pool,
    ffi::BufferR2<ffi::S32> atoms,ffi::BufferR2<ffi::S32> basis,
    ffi::BufferR1<ffi::F64> environment,ffi::BufferR3<ffi::F64> density,
    ffi::BufferR1<ffi::F64> direction,ffi::Buffer<ffi::F64> vector,
    ffi::ResultBuffer<ffi::F64> result,int32_t order,int32_t cart,
    int32_t with_j,int32_t with_k,int32_t workers) {
  return ParallelDirectJKGeometryImpl<true>(pool,atoms,basis,environment,density,
      direction,vector,result,order,cart,with_j,with_k,workers);
}

static ffi::Error DirectJKGeometryScreenedJVP(ffi::BufferR2<ffi::S32> atoms,
    ffi::BufferR2<ffi::S32> basis,ffi::BufferR1<ffi::F64> environment,
    ffi::BufferR3<ffi::F64> density,ffi::BufferR3<ffi::F64> reference,
    ffi::BufferR1<ffi::F64> direction,ffi::Buffer<ffi::F64> vector,
    ffi::ResultBuffer<ffi::F64> result,int32_t order,int32_t cart,
    int32_t with_j,int32_t with_k,double cutoff) {
  try {
    IntegralTables t(atoms,basis,environment,4,cart,true);
    if (reference.dimensions()[1]!=t.n || reference.dimensions()[2]!=t.n)
      throw std::invalid_argument("Direct J/K screen reference shape mismatch");
    const auto* density_reference=reference.dimensions()[0] ? &reference:nullptr;
    ERIQuartetScreen screen(t,cart,cutoff,with_j,with_k,density_reference);
    DirectJKGeometryCompute<false>(atoms,basis,environment,density,direction,
        vector,result,order,cart,with_j,with_k,0,-1,0,1,&screen);
    return ffi::Error::Success();
  } catch(const std::invalid_argument& error) {
    return ffi::Error::InvalidArgument(error.what());
  } catch(const std::exception& error) {
    return ffi::Error::Internal(error.what());
  }
}

template<bool batched>
static ffi::Future DirectJKGeometryScreenedVJP(ffi::ThreadPool pool,
    ffi::BufferR2<ffi::S32> atoms,ffi::BufferR2<ffi::S32> basis,
    ffi::BufferR1<ffi::F64> environment,ffi::BufferR3<ffi::F64> density,
    ffi::BufferR3<ffi::F64> reference,ffi::BufferR1<ffi::F64> direction,
    ffi::Buffer<ffi::F64> vector,ffi::ResultBuffer<ffi::F64> result,
    int32_t order,int32_t cart,int32_t with_j,int32_t with_k,double cutoff,int32_t workers) {
  return ParallelDirectJKGeometryImpl<true,batched>(pool,atoms,basis,environment,density,
      direction,vector,result,order,cart,with_j,with_k,workers,cutoff,
      cutoff==0. ? nullptr:&reference);
}

static ffi::Future ParallelDirectJKGeometryJVP(ffi::ThreadPool pool,
    ffi::BufferR2<ffi::S32> atoms,ffi::BufferR2<ffi::S32> basis,
    ffi::BufferR1<ffi::F64> environment,ffi::BufferR3<ffi::F64> density,
    ffi::BufferR3<ffi::F64> reference,ffi::BufferR1<ffi::F64> direction,
    ffi::Buffer<ffi::F64> vector,ffi::ResultBuffer<ffi::F64> result,
    int32_t order,int32_t cart,int32_t with_j,int32_t with_k,double cutoff,
    int32_t workers,int64_t private_output_bytes) {
  return ParallelDirectJKGeometryImpl<false>(pool,atoms,basis,environment,density,
      direction,vector,result,order,cart,with_j,with_k,workers,cutoff,
      cutoff==0. ? nullptr:&reference,private_output_bytes);
}

extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFDirectJKGeometryJVP(XLA_FFI_CallFrame*);
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFDirectJKGeometryVJP(XLA_FFI_CallFrame*);
#define DIRECT_GEOMETRY_BIND ffi::Ffi::Bind().Arg<ffi::BufferR2<ffi::S32>>() \
    .Arg<ffi::BufferR2<ffi::S32>>().Arg<ffi::BufferR1<ffi::F64>>() \
    .Arg<ffi::BufferR3<ffi::F64>>().Arg<ffi::BufferR1<ffi::F64>>() \
    .Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>() \
    .Attr<int32_t>("order").Attr<int32_t>("cart") \
    .Attr<int32_t>("with_j").Attr<int32_t>("with_k")
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFDirectJKGeometryJVP,DirectJKGeometry<false>,DIRECT_GEOMETRY_BIND);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFDirectJKGeometryVJP,DirectJKGeometry<true>,DIRECT_GEOMETRY_BIND);
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFDirectJKGeometryVJPParallel(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFDirectJKGeometryVJPParallel,ParallelDirectJKGeometryVJP,
    ffi::Ffi::Bind().Ctx<ffi::ThreadPool>().Arg<ffi::BufferR2<ffi::S32>>()
      .Arg<ffi::BufferR2<ffi::S32>>().Arg<ffi::BufferR1<ffi::F64>>()
      .Arg<ffi::BufferR3<ffi::F64>>().Arg<ffi::BufferR1<ffi::F64>>()
      .Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>()
      .Attr<int32_t>("order").Attr<int32_t>("cart")
      .Attr<int32_t>("with_j").Attr<int32_t>("with_k").Attr<int32_t>("workers"));

extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFDirectJKGeometryScreenedJVP(XLA_FFI_CallFrame*);
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFDirectJKGeometryScreenedVJP(XLA_FFI_CallFrame*);
#define SCREENED_DIRECT_GEOMETRY_BIND \
    .Arg<ffi::BufferR2<ffi::S32>>().Arg<ffi::BufferR2<ffi::S32>>() \
    .Arg<ffi::BufferR1<ffi::F64>>().Arg<ffi::BufferR3<ffi::F64>>() \
    .Arg<ffi::BufferR3<ffi::F64>>().Arg<ffi::BufferR1<ffi::F64>>() \
    .Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>() \
    .Attr<int32_t>("order").Attr<int32_t>("cart") \
    .Attr<int32_t>("with_j").Attr<int32_t>("with_k").Attr<double>("cutoff")
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFDirectJKGeometryScreenedJVP,DirectJKGeometryScreenedJVP,
    ffi::Ffi::Bind() SCREENED_DIRECT_GEOMETRY_BIND);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFDirectJKGeometryScreenedVJP,DirectJKGeometryScreenedVJP<false>,
    ffi::Ffi::Bind().Ctx<ffi::ThreadPool>() SCREENED_DIRECT_GEOMETRY_BIND .Attr<int32_t>("workers"));
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFDirectJKGeometryVJPBatch(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFDirectJKGeometryVJPBatch,DirectJKGeometryScreenedVJP<true>,
    ffi::Ffi::Bind().Ctx<ffi::ThreadPool>() SCREENED_DIRECT_GEOMETRY_BIND .Attr<int32_t>("workers"));
extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFDirectJKGeometryJVPParallel(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFDirectJKGeometryJVPParallel,ParallelDirectJKGeometryJVP,
    ffi::Ffi::Bind().Ctx<ffi::ThreadPool>() SCREENED_DIRECT_GEOMETRY_BIND
      .Attr<int32_t>("workers").Attr<int64_t>("private_output_bytes"));
