#include "CommonPlummCVBiasKernels.h"
#include "CommonPlummExpandedKernel.h"
#include "CudaContext.h"
#include "CudaPlatform.h"
#include "CudaQueue.h"
#include "openmm/KernelFactory.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"

using namespace OpenMM;
using namespace PlummPlugin;
using namespace std;

namespace {

/** A stream of the highest priority, destroyed with the queue. */
class PriorityQueue : public CudaQueue {
public:
    explicit PriorityQueue(CUstream stream) : CudaQueue(stream), stream(stream) {
    }
    ~PriorityQueue() {
        cuStreamDestroy(stream);
    }
private:
    CUstream stream;
};

/**
 * The CV forces' side queue (PlummSideQueue) at the highest stream priority: the block scheduler then places their
 * few work groups as soon as multiprocessors free up, instead of after every block of a large kernel (the nonbonded)
 * enqueued before them.
 */
ComputeQueue createPriorityQueue(ComputeContext& cc) {
    int least, greatest;
    CUstream stream;
    if (cuCtxGetStreamPriorityRange(&least, &greatest) != CUDA_SUCCESS ||
            cuStreamCreateWithPriority(&stream, CU_STREAM_NON_BLOCKING, greatest) != CUDA_SUCCESS)
        return cc.createQueue();
    return make_shared<PriorityQueue>(stream);
}

class CudaCVBiasKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(string name, const Platform& platform, ContextImpl& context) const {
        CudaPlatform::PlatformData& data = *static_cast<CudaPlatform::PlatformData*>(context.getPlatformData());
        if (data.contexts.size() != 1)
            throw OpenMMException("CVBiasForce supports a single CUDA device");
        if (name == CalcCVBiasKernel::Name())
            return new CommonCalcCVBiasKernel(name, platform, *data.contexts[0], createPriorityQueue);
        if (name == CalcExpandedEnergyKernel::Name())
            return new CommonCalcExpandedEnergyKernel(name, platform, *data.contexts[0], [](ContextImpl& inner) -> ComputeContext& {
                return *static_cast<CudaPlatform::PlatformData*>(inner.getPlatformData())->contexts[0];
            });
        throw OpenMMException((string("Tried to create kernel with illegal kernel name '")+name+"'").c_str());
    }
};

} // namespace

extern "C" OPENMM_EXPORT void registerPlatforms() {
}

extern "C" OPENMM_EXPORT void registerKernelFactories() {
    try {
        Platform& platform = Platform::getPlatformByName("CUDA");
        platform.registerKernelFactory(CalcCVBiasKernel::Name(), new CudaCVBiasKernelFactory());
        platform.registerKernelFactory(CalcExpandedEnergyKernel::Name(), new CudaCVBiasKernelFactory());
    }
    catch (const OpenMMException&) {
    }
}
