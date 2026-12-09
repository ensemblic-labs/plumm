#include "PlummExpandedEnergy.h"
#include "openmm/NonbondedForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/serialization/SerializationNode.h"
#include "openmm/serialization/SerializationProxy.h"
#include "openmm/serialization/XmlSerializer.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/ForceImpl.h"
#include <cmath>
#include <memory>
#include <typeinfo>

using namespace OpenMM;
using namespace PlummPlugin;
using namespace std;

ExpandedEnergyForce::ExpandedEnergyForce(int slots, double kT) : slots(slots), kT(kT) {
    if (slots < 1)
        throw OpenMMException("ExpandedEnergyForce: at least one slot is needed");
    if (!(kT > 0) || !std::isfinite(kT))
        throw OpenMMException("ExpandedEnergyForce: kT must be positive");
}

ExpandedEnergyForce::~ExpandedEnergyForce() {
    for (Force* force : forces)
        delete force;
}

int ExpandedEnergyForce::addEnergyForce(Force* force) {
    forces.push_back(force);
    return forces.size()-1;
}

const Force& ExpandedEnergyForce::getEnergyForce(int index) const {
    if (index < 0 || index >= (int) forces.size())
        throw OpenMMException("ExpandedEnergyForce: force index out of range");
    return *forces[index];
}

bool ExpandedEnergyForce::usesPeriodicBoundaryConditions() const {
    for (const Force* force : forces)
        if (force->usesPeriodicBoundaryConditions())
            return true;
    return false;
}

namespace {

class ExpandedEnergyForceImpl : public ForceImpl {
public:
    explicit ExpandedEnergyForceImpl(const ExpandedEnergyForce& owner) : owner(owner), innerIntegrator(1.0) {
    }
    const ExpandedEnergyForce& getOwner() const {
        return owner;
    }
    void initialize(ContextImpl& context) {
        // The inner System: every particle, and clones of the forces in one group (as CustomCVForceImpl).
        const System& system = context.getSystem();
        Vec3 a, b, c;
        system.getDefaultPeriodicBoxVectors(a, b, c);
        innerSystem.setDefaultPeriodicBoxVectors(a, b, c);
        for (int i = 0; i < system.getNumParticles(); i++)
            innerSystem.addParticle(system.getParticleMass(i));
        for (int i = 0; i < owner.getNumEnergyForces(); i++) {
            Force* force = XmlSerializer::clone<Force>(owner.getEnergyForce(i));
            force->setForceGroup(0);
            NonbondedForce* nonbonded = dynamic_cast<NonbondedForce*>(force);
            if (nonbonded != nullptr)
                nonbonded->setReciprocalSpaceForceGroup(-1);
            innerSystem.addForce(force);
        }
        innerContext.reset(context.createLinkedContext(innerSystem, innerIntegrator));
        innerContext->setPositions(vector<Vec3>(system.getNumParticles(), Vec3()));
        kernel = context.getPlatform().createKernel(CalcExpandedEnergyKernel::Name(), context);
        kernel.getAs<CalcExpandedEnergyKernel>().initialize(system, owner, getContextImpl(*innerContext));
    }
    double calcForcesAndEnergy(ContextImpl& context, bool includeForces, bool includeEnergy, int groups) {
        if ((groups & (1<<owner.getForceGroup())) == 0)
            return 0.0;
        return kernel.getAs<CalcExpandedEnergyKernel>().execute(context, getContextImpl(*innerContext), includeForces,
                                                                includeEnergy);
    }
    void updateContextState(ContextImpl& context, bool& forcesInvalid) {
    }
    map<string, double> getDefaultParameters() {
        return innerContext->getParameters();
    }
    vector<string> getKernelNames() {
        return {CalcExpandedEnergyKernel::Name()};
    }
    CalcExpandedEnergyKernel& getKernel() {
        return kernel.getAs<CalcExpandedEnergyKernel>();
    }
private:
    const ExpandedEnergyForce& owner;
    System innerSystem;
    VerletIntegrator innerIntegrator;
    unique_ptr<Context> innerContext;
    Kernel kernel;
};

class ExpandedEnergyForceProxy : public SerializationProxy {
public:
    ExpandedEnergyForceProxy() : SerializationProxy("PlummExpandedEnergyForce") {
    }
    void serialize(const void* object, SerializationNode& node) const {
        const ExpandedEnergyForce& force = *reinterpret_cast<const ExpandedEnergyForce*>(object);
        node.setIntProperty("version", 1);
        node.setIntProperty("forceGroup", force.getForceGroup());
        node.setStringProperty("name", force.getName());
        node.setIntProperty("slots", force.getNumSlots());
        node.setDoubleProperty("kT", force.getKT());
        SerializationNode& forces = node.createChildNode("Forces");
        for (int i = 0; i < force.getNumEnergyForces(); i++)
            forces.createChildNode("Force", &force.getEnergyForce(i));
    }
    void* deserialize(const SerializationNode& node) const {
        if (node.getIntProperty("version") != 1)
            throw OpenMMException("Unsupported version number");
        ExpandedEnergyForce* force = new ExpandedEnergyForce(node.getIntProperty("slots"), node.getDoubleProperty("kT"));
        try {
            force->setForceGroup(node.getIntProperty("forceGroup"));
            force->setName(node.getStringProperty("name"));
            for (const SerializationNode& child : node.getChildNode("Forces").getChildren())
                force->addEnergyForce(child.decodeObject<Force>());
        }
        catch (...) {
            delete force;
            throw;
        }
        return force;
    }
};

} // namespace

ForceImpl* ExpandedEnergyForce::createImpl() const {
    if (forces.empty())
        throw OpenMMException("ExpandedEnergyForce: add at least one force");
    return new ExpandedEnergyForceImpl(*this);
}

void ExpandedEnergyForce::setTemperatureParameters(Context& context, const vector<double>& slopes,
                                                   const vector<double>& offsets) const {
    if (slopes.size() != offsets.size() || (int) slopes.size() > slots)
        throw OpenMMException("ExpandedEnergyForce: expected as many slopes as offsets, at most one per slot");
    dynamic_cast<ExpandedEnergyForceImpl&>(getImplInContext(context)).getKernel().setTemperatureParameters(
        getContextImpl(context), slopes, offsets);
}

vector<double> ExpandedEnergyForce::getLastEnergies(Context& context) const {
    return dynamic_cast<ExpandedEnergyForceImpl&>(getImplInContext(context)).getKernel().getLastEnergies(
        getContextImpl(context));
}

#if defined(__GNUC__)
__attribute__((constructor))
#endif
static void registerExpandedEnergyProxy() {
    SerializationProxy::registerProxy(typeid(ExpandedEnergyForce), new ExpandedEnergyForceProxy());
}
