#include "PlummCVBias.h"
#include "openmm/OpenMMException.h"
#include "openmm/serialization/SerializationNode.h"
#include "openmm/serialization/SerializationProxy.h"
#include <cmath>
#include <typeinfo>

using namespace OpenMM;
using namespace PlummPlugin;
using namespace std;

namespace {

class CVBiasForceProxy : public SerializationProxy {
public:
    CVBiasForceProxy() : SerializationProxy("PlummCVBiasForce") {
    }
    void serialize(const void* object, SerializationNode& node) const {
        const CVBiasForce& force = *reinterpret_cast<const CVBiasForce*>(object);
        node.setIntProperty("version", 2);
        node.setIntProperty("forceGroup", force.getForceGroup());
        node.setStringProperty("name", force.getName());
        node.setIntProperty("stride", force.getStride());
        node.setDoubleProperty("updateFrom", force.getUpdateFrom());
        bool bounded = std::isfinite(force.getUpdateUntil());
        node.setBoolProperty("bounded", bounded);
        node.setDoubleProperty("updateUntil", bounded ? force.getUpdateUntil() : 0.0);
        SerializationNode& cvs = node.createChildNode("CVs");
        for (int i = 0; i < force.getNumCVs(); i++) {
            SerializationNode& cv = cvs.createChildNode("CV");
            cv.setIntProperty("type", force.getCVType(i));
            cv.setBoolProperty("pbc", force.getCVUsesPeriodicBoundaryConditions(i));
            vector<int> atoms = force.getCVAtoms(i);
            const int type = force.getCVType(i), split = force.getCVGroupSplit(i);
            if (type == CVBiasForce::RadiusOfGyration) {
                cv.setBoolProperty("squared", force.getCVParameters(i)[0] != 0);
                SerializationNode& particles = cv.createChildNode("Particles");
                for (int atom : atoms)
                    particles.createChildNode("Particle").setIntProperty("index", atom);
                continue;
            }
            if (type == CVBiasForce::CentroidDistance || type == CVBiasForce::PairSum) {
                for (int g = 0; g < 2; g++) {
                    SerializationNode& group = cv.createChildNode(g == 0 ? "Group1" : "Group2");
                    for (int j = (g == 0 ? 0 : split); j < (g == 0 ? split : (int) atoms.size()); j++) {
                        SerializationNode& particle = group.createChildNode("Particle").setIntProperty("index", atoms[j]);
                        if (type == CVBiasForce::CentroidDistance)
                            particle.setDoubleProperty("weight", force.getCVWeights(i)[j]);
                    }
                }
                if (type == CVBiasForce::PairSum) {
                    cv.setStringProperty("expression", force.getCVExpression(i));
                    cv.setDoubleProperty("cutoff", force.getCVParameters(i)[0]);
                    cv.setDoubleProperty("switchingDistance", force.getCVParameters(i)[1]);
                    SerializationNode& excluded = cv.createChildNode("Exclusions");
                    for (const pair<int, int>& e : force.getCVExclusions(i))
                        excluded.createChildNode("Exclusion").setIntProperty("p1", e.first).setIntProperty("p2", e.second);
                }
                continue;
            }
            if (type == CVBiasForce::FrameCV) {
                const CVBiasForce::FrameTerms& terms = force.getFrameTerms(i);
                cv.setIntProperty("mode", terms.mode);
                cv.setBoolProperty("framePbc", terms.framePbc);
                cv.setBoolProperty("pointPbc", terms.pointPbc);
                cv.setStringProperty("expression", terms.expression);
                cv.setDoubleProperty("ox", terms.origin[0]).setDoubleProperty("oy", terms.origin[1])
                    .setDoubleProperty("oz", terms.origin[2]);
                SerializationNode& particles = cv.createChildNode("Particles");
                for (int atom : atoms)
                    particles.createChildNode("Particle").setIntProperty("index", atom);
                SerializationNode& frame = cv.createChildNode("Template");
                for (int j = 0; j < terms.frameAtoms; j++)
                    frame.createChildNode("Atom").setDoubleProperty("x", terms.reference[3*j])
                        .setDoubleProperty("y", terms.reference[3*j+1]).setDoubleProperty("z", terms.reference[3*j+2])
                        .setDoubleProperty("weight", terms.weights[j]);
                SerializationNode& point = cv.createChildNode("Point");
                for (int j = 0; j < (int) terms.pointMembers.size(); j++)
                    point.createChildNode("Member").setIntProperty("index", terms.pointMembers[j])
                        .setDoubleProperty("weight", terms.pointWeights[j]);
                SerializationNode& partners = cv.createChildNode("Partners");
                for (int j : terms.partners)
                    partners.createChildNode("Partner").setIntProperty("index", j);
                SerializationNode& sw = cv.createChildNode("Switch");
                if (terms.switchParameters.size() == 5)
                    sw.setDoubleProperty("r0", terms.switchParameters[0]).setDoubleProperty("d0", terms.switchParameters[1])
                        .setIntProperty("nn", (int) terms.switchParameters[2]).setIntProperty("mm", (int) terms.switchParameters[3])
                        .setDoubleProperty("dmax", terms.switchParameters[4]);
                continue;
            }
            if (type == CVBiasForce::SwitchingSum) {
                const CVBiasForce::SwitchingTerms& terms = force.getSwitchingTerms(i);
                cv.setBoolProperty("squaredDistance", terms.squaredDistance);
                cv.setBoolProperty("cmdist", terms.cmdist);
                SerializationNode& particles = cv.createChildNode("Particles");
                for (int atom : atoms)
                    particles.createChildNode("Particle").setIntProperty("index", atom);
                SerializationNode& centers = cv.createChildNode("Centers");
                for (int c = 0; c+1 < (int) terms.centerStarts.size(); c++) {
                    SerializationNode& center = centers.createChildNode("Center");
                    for (int j = terms.centerStarts[c]; j < terms.centerStarts[c+1]; j++)
                        center.createChildNode("Member").setIntProperty("index", terms.centerMembers[j])
                            .setDoubleProperty("weight", terms.centerWeights[j]);
                }
                SerializationNode& switches = cv.createChildNode("Switches");
                for (int k = 0; k < (int) terms.switches.size()/5; k++)
                    switches.createChildNode("Switch").setDoubleProperty("r0", terms.switches[5*k])
                        .setDoubleProperty("d0", terms.switches[5*k+1]).setIntProperty("nn", (int) terms.switches[5*k+2])
                        .setIntProperty("mm", (int) terms.switches[5*k+3]).setDoubleProperty("dmax", terms.switches[5*k+4]);
                SerializationNode& pairs = cv.createChildNode("Pairs");
                for (int k = 0; k < (int) terms.pairSwitches.size(); k++)
                    pairs.createChildNode("Pair").setIntProperty("a", terms.pairs[2*k]).setIntProperty("b", terms.pairs[2*k+1])
                        .setIntProperty("switch", terms.pairSwitches[k]).setDoubleProperty("weight", terms.pairWeights[k])
                        .setDoubleProperty("reference", terms.pairReferences[k]);
                continue;
            }
            if (type == CVBiasForce::RMSD || type == CVBiasForce::PlumedRMSD) {
                const vector<Vec3>& reference = force.getRMSDReferencePositions(i);
                const int n = atoms.size();
                if (type == CVBiasForce::PlumedRMSD) {
                    cv.setBoolProperty("optimal", force.getCVParameters(i)[0] != 0);
                    cv.setBoolProperty("squared", force.getCVParameters(i)[1] != 0);
                }
                SerializationNode& particles = cv.createChildNode("Particles");
                for (int j = 0; j < n; j++) {
                    SerializationNode& particle = particles.createChildNode("Particle").setIntProperty("index", atoms[j])
                        .setDoubleProperty("x", reference[j][0]).setDoubleProperty("y", reference[j][1])
                        .setDoubleProperty("z", reference[j][2]);
                    if (type == CVBiasForce::PlumedRMSD)
                        particle.setDoubleProperty("align", force.getCVWeights(i)[j])
                            .setDoubleProperty("displace", force.getCVWeights(i)[n+j]);
                }
                continue;
            }
            for (int j = 0; j < atoms.size(); j++)
                cv.setIntProperty("p"+to_string(j+1), atoms[j]);
        }
        if (force.hasBiasExpression())
            node.setStringProperty("biasExpression", force.getBiasExpression());
        node.setBoolProperty("hasBiasGrid", force.hasBiasGrid());
        if (force.hasBiasGrid()) {
            SerializationNode& grid = node.createChildNode("BiasGrid").setBoolProperty("periodic", force.getBiasGridPeriodic());
            SerializationNode& axes = grid.createChildNode("Axes");
            for (int i = 0; i < force.getBiasGridSizes().size(); i++)
                axes.createChildNode("Axis").setIntProperty("size", force.getBiasGridSizes()[i])
                    .setDoubleProperty("min", force.getBiasGridMinima()[i]).setDoubleProperty("max", force.getBiasGridMaxima()[i]);
            SerializationNode& values = grid.createChildNode("Values");
            for (double v : force.getBiasGridValues())
                values.createChildNode("V").setDoubleProperty("v", v);
        }
        if (force.hasExtendedSystem()) {
            node.setBoolProperty("hasExtendedSystem", true);
            SerializationNode& axes = node.createChildNode("ExtendedSystem");
            for (int i = 0; i < force.getExtendedBins().size(); i++)
                axes.createChildNode("Axis").setIntProperty("bins", force.getExtendedBins()[i])
                    .setDoubleProperty("min", force.getExtendedMinima()[i])
                    .setDoubleProperty("max", force.getExtendedMaxima()[i]);
        }
    }
    void* deserialize(const SerializationNode& node) const {
        if (node.getIntProperty("version") < 1 || node.getIntProperty("version") > 2)
            throw OpenMMException("Unsupported version number");
        CVBiasForce* force = new CVBiasForce();
        try {
            force->setForceGroup(node.getIntProperty("forceGroup"));
            force->setName(node.getStringProperty("name"));
            if (node.getIntProperty("stride") > 0) {
                double until = node.getBoolProperty("bounded") ? node.getDoubleProperty("updateUntil")
                                                               : numeric_limits<double>::infinity();
                force->setTracking(node.getIntProperty("stride"), node.getDoubleProperty("updateFrom"), until);
            }
            for (const SerializationNode& cv : node.getChildNode("CVs").getChildren()) {
                bool pbc = cv.getBoolProperty("pbc");
                int type = cv.getIntProperty("type");
                if (type == CVBiasForce::Distance)
                    force->addDistance(cv.getIntProperty("p1"), cv.getIntProperty("p2"), pbc);
                else if (type == CVBiasForce::Torsion)
                    force->addTorsion(cv.getIntProperty("p1"), cv.getIntProperty("p2"),
                                      cv.getIntProperty("p3"), cv.getIntProperty("p4"), pbc);
                else if (type == CVBiasForce::Angle)
                    force->addAngle(cv.getIntProperty("p1"), cv.getIntProperty("p2"), cv.getIntProperty("p3"), pbc);
                else if (type == CVBiasForce::RadiusOfGyration) {
                    vector<int> particles;
                    for (const SerializationNode& p : cv.getChildNode("Particles").getChildren())
                        particles.push_back(p.getIntProperty("index"));
                    force->addRadiusOfGyration(particles, cv.getBoolProperty("squared"));
                }
                else if (type == CVBiasForce::CentroidDistance || type == CVBiasForce::PairSum) {
                    vector<int> groups[2];
                    vector<double> weights[2];
                    for (int g = 0; g < 2; g++)
                        for (const SerializationNode& p : cv.getChildNode(g == 0 ? "Group1" : "Group2").getChildren()) {
                            groups[g].push_back(p.getIntProperty("index"));
                            if (type == CVBiasForce::CentroidDistance)
                                weights[g].push_back(p.getDoubleProperty("weight"));
                        }
                    if (type == CVBiasForce::CentroidDistance)
                        force->addCentroidDistance(groups[0], weights[0], groups[1], weights[1], pbc);
                    else {
                        vector<pair<int, int> > exclusions;
                        for (const SerializationNode& e : cv.getChildNode("Exclusions").getChildren())
                            exclusions.emplace_back(e.getIntProperty("p1"), e.getIntProperty("p2"));
                        force->addPairSum(groups[0], groups[1], exclusions, cv.getStringProperty("expression"),
                                          cv.getDoubleProperty("cutoff"), cv.getDoubleProperty("switchingDistance"), pbc);
                    }
                }
                else if (type == CVBiasForce::RMSD || type == CVBiasForce::PlumedRMSD) {
                    vector<int> particles;
                    vector<Vec3> reference;
                    vector<double> align, displace;
                    for (const SerializationNode& p : cv.getChildNode("Particles").getChildren()) {
                        particles.push_back(p.getIntProperty("index"));
                        reference.push_back(Vec3(p.getDoubleProperty("x"), p.getDoubleProperty("y"),
                                                 p.getDoubleProperty("z")));
                        if (type == CVBiasForce::PlumedRMSD) {
                            align.push_back(p.getDoubleProperty("align"));
                            displace.push_back(p.getDoubleProperty("displace"));
                        }
                    }
                    if (type == CVBiasForce::RMSD)
                        force->addRMSD(particles, reference);
                    else
                        force->addPlumedRMSD(particles, reference, align, displace, cv.getBoolProperty("optimal"),
                                             cv.getBoolProperty("squared"), pbc);
                }
                else if (type == CVBiasForce::FrameCV) {
                    vector<int> particles;
                    for (const SerializationNode& p : cv.getChildNode("Particles").getChildren())
                        particles.push_back(p.getIntProperty("index"));
                    CVBiasForce::FrameTerms terms;
                    terms.mode = cv.getIntProperty("mode");
                    terms.framePbc = cv.getBoolProperty("framePbc");
                    terms.pointPbc = cv.getBoolProperty("pointPbc");
                    terms.expression = cv.getStringProperty("expression");
                    terms.origin = {cv.getDoubleProperty("ox"), cv.getDoubleProperty("oy"), cv.getDoubleProperty("oz")};
                    for (const SerializationNode& a : cv.getChildNode("Template").getChildren()) {
                        terms.reference.insert(terms.reference.end(), {a.getDoubleProperty("x"), a.getDoubleProperty("y"),
                                                                       a.getDoubleProperty("z")});
                        terms.weights.push_back(a.getDoubleProperty("weight"));
                    }
                    terms.frameAtoms = terms.weights.size();
                    for (const SerializationNode& m : cv.getChildNode("Point").getChildren()) {
                        terms.pointMembers.push_back(m.getIntProperty("index"));
                        terms.pointWeights.push_back(m.getDoubleProperty("weight"));
                    }
                    for (const SerializationNode& m : cv.getChildNode("Partners").getChildren())
                        terms.partners.push_back(m.getIntProperty("index"));
                    const SerializationNode& sw = cv.getChildNode("Switch");
                    if (sw.hasProperty("r0"))
                        terms.switchParameters = {sw.getDoubleProperty("r0"), sw.getDoubleProperty("d0"),
                                                  (double) sw.getIntProperty("nn"), (double) sw.getIntProperty("mm"),
                                                  sw.getDoubleProperty("dmax")};
                    force->addFrameCV(particles, terms, pbc);
                }
                else if (type == CVBiasForce::SwitchingSum) {
                    vector<int> particles;
                    for (const SerializationNode& p : cv.getChildNode("Particles").getChildren())
                        particles.push_back(p.getIntProperty("index"));
                    CVBiasForce::SwitchingTerms terms;
                    terms.squaredDistance = cv.getBoolProperty("squaredDistance");
                    terms.cmdist = cv.getBoolProperty("cmdist");
                    terms.centerStarts.push_back(0);
                    for (const SerializationNode& center : cv.getChildNode("Centers").getChildren()) {
                        for (const SerializationNode& member : center.getChildren()) {
                            terms.centerMembers.push_back(member.getIntProperty("index"));
                            terms.centerWeights.push_back(member.getDoubleProperty("weight"));
                        }
                        terms.centerStarts.push_back(terms.centerMembers.size());
                    }
                    for (const SerializationNode& sw : cv.getChildNode("Switches").getChildren())
                        terms.switches.insert(terms.switches.end(), {sw.getDoubleProperty("r0"), sw.getDoubleProperty("d0"),
                            (double) sw.getIntProperty("nn"), (double) sw.getIntProperty("mm"), sw.getDoubleProperty("dmax")});
                    for (const SerializationNode& pair : cv.getChildNode("Pairs").getChildren()) {
                        terms.pairs.push_back(pair.getIntProperty("a"));
                        terms.pairs.push_back(pair.getIntProperty("b"));
                        terms.pairSwitches.push_back(pair.getIntProperty("switch"));
                        terms.pairWeights.push_back(pair.getDoubleProperty("weight"));
                        terms.pairReferences.push_back(pair.getDoubleProperty("reference"));
                    }
                    force->addSwitchingSum(particles, terms, pbc);
                }
                else
                    throw OpenMMException("Unknown CVBiasForce CV type");
            }
            if (node.hasProperty("biasExpression"))
                force->setBiasExpression(node.getStringProperty("biasExpression"));
            if (node.getBoolProperty("hasBiasGrid")) {
                const SerializationNode& grid = node.getChildNode("BiasGrid");
                vector<int> sizes;
                vector<double> minima, maxima, values;
                for (const SerializationNode& axis : grid.getChildNode("Axes").getChildren()) {
                    sizes.push_back(axis.getIntProperty("size"));
                    minima.push_back(axis.getDoubleProperty("min"));
                    maxima.push_back(axis.getDoubleProperty("max"));
                }
                for (const SerializationNode& v : grid.getChildNode("Values").getChildren())
                    values.push_back(v.getDoubleProperty("v"));
                force->setBiasGrid(sizes, minima, maxima, values, grid.getBoolProperty("periodic"));
            }
            if (node.getBoolProperty("hasExtendedSystem", false)) {
                vector<int> bins;
                vector<double> minima, maxima;
                for (const SerializationNode& axis : node.getChildNode("ExtendedSystem").getChildren()) {
                    bins.push_back(axis.getIntProperty("bins"));
                    minima.push_back(axis.getDoubleProperty("min"));
                    maxima.push_back(axis.getDoubleProperty("max"));
                }
                force->setExtendedSystem(bins, minima, maxima);
            }
        }
        catch (...) {
            delete force;
            throw;
        }
        return force;
    }
};

} // namespace

#if defined(__GNUC__)
__attribute__((constructor))
#endif
static void registerPlummSerializationProxies() {
    SerializationProxy::registerProxy(typeid(CVBiasForce), new CVBiasForceProxy());
}
