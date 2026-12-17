// AUROC by multiplicity-weighted midranks, sorted ascending, tie-end markers.
// pair credit, expected top selection and mixed-task membership are fixed per task.
#include <cmath>
extern "C" void draws(int n, int tasks, int reps, const int *rows, const double *credit,
                      const int *weights, double *out) {
    // Keep multiply and add separately rounded, as in the reference bootstrap.
    // Fused operations can shift tied paired differences across zero on ARM.
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    for(int b=0;b<reps;b++,weights+=tasks,out+=3){
        double pos=0,neg=0,p=0,q=0,wins=0,eligible=0,pair=0,top=0;
        for(int i=0;i<n;i++){
            int w=weights[rows[3*i]];
            p+=w*rows[3*i+1]; q+=w*(1-rows[3*i+1]);
            if(rows[3*i+2]){
                wins+=p*(neg+0.5*q);
                pos+=p; neg+=q; p=q=0;
            }
        }
        for(int j=0;j<tasks;j++){
            pair+=credit[3*j]*weights[j];
            eligible+=credit[3*j+1]*weights[j];
            top+=credit[3*j+2]*weights[j];
        }
        out[0]=pos*neg>0 ? wins/(pos*neg) : NAN;
        out[1]=eligible>0 ? pair/eligible : NAN;
        out[2]=top/tasks;
    }
}
