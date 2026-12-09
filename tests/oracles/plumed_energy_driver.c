/* Run PLUMED on a prescribed potential-energy sequence (one value per line on stdin), with one fixed atom:
   plumed_energy_driver plumed.dat timestep < energies. Each line is one MD step, from step 0. */
#include "Plumed.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s plumed.dat timestep < energies\n", argv[0]);
        return 1;
    }
    plumed p = plumed_create();
    int natoms = 1;
    double timestep = atof(argv[2]);
    plumed_cmd(p, "setNatoms", &natoms);
    plumed_cmd(p, "setMDEngine", "energy-driver");
    plumed_cmd(p, "setTimestep", &timestep);
    plumed_cmd(p, "setPlumedDat", argv[1]);
    plumed_cmd(p, "setLogFile", "plumed.log");
    plumed_cmd(p, "init", NULL);
    double position[3] = {0, 0, 0}, force[3], mass = 1, charge = 0, virial[9];
    double box[9] = {10, 0, 0, 0, 10, 0, 0, 0, 10};
    double energy;
    long long step = 0;
    while (scanf("%lf", &energy) == 1) {
        for (int k = 0; k < 9; k++)
            virial[k] = 0;
        force[0] = force[1] = force[2] = 0;
        plumed_cmd(p, "setStepLongLong", &step);
        plumed_cmd(p, "setPositions", position);
        plumed_cmd(p, "setMasses", &mass);
        plumed_cmd(p, "setCharges", &charge);
        plumed_cmd(p, "setForces", force);
        plumed_cmd(p, "setVirial", virial);
        plumed_cmd(p, "setBox", box);
        plumed_cmd(p, "prepareCalc", NULL);
        plumed_cmd(p, "setEnergy", &energy);
        plumed_cmd(p, "performCalc", NULL);
        step++;
    }
    plumed_finalize(p);
    return 0;
}
