// Independent bootstrap implementation. Each task occupies adjacent rows.
// Scan scores from highest to lowest and credit negatives against higher positives.
#include <algorithm>
#include <vector>
#include <numeric>
#include <cmath>
extern "C" void ref(int n, int nt, int reps, int *tasks, int *labels, double *s,
                    int *mult, double *dest) {
    std::vector<int> order(n),equal(n);
    std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](int i,int j){return s[i]>s[j];});
    for(int i=0;i<n;++i) equal[i]=(i+1<n && s[order[i]]==s[order[i+1]]);
    std::vector<double> credit(nt),top(nt);
    for(int i=0,end; i<n; i=end) {
        int t=tasks[i];end=i+1;
        while(end<n && tasks[end]==t) ++end;
        double high=*std::max_element(s+i,s+end);
        int denom=0,ties=0;
        for(int j=i;j<end;++j) {
            if(s[j]==high) {++ties;top[t]+=labels[j];}
            if(labels[j]) for(int k=i;k<end;++k) if(!labels[k]) {
                ++denom;
                credit[t]+=s[j]>s[k]?1:(s[j]==s[k]?.5:0);
            }
        }
        credit[t]=denom?credit[t]/denom:-1;
        top[t]/=ties;
    }
    for(int r=0;r<reps;++r,mult+=nt,dest+=3) {
        long long pos=0,neg=0,above=0,below=0,wins2=0;
        for(int i=0;i<n;++i){
            int j=order[i],w=mult[tasks[j]];
            pos+=w*labels[j];neg+=w*(1-labels[j]);
            if(!equal[i]){
                wins2+=neg*(2*above+pos);
                above+=pos;below+=neg;pos=neg=0;
            }
        }
        double a=0,b=0;int m=0;
        for(int t=0;t<nt;++t){
            b+=top[t]*mult[t];
            if(credit[t]>=0){m+=mult[t];a+=credit[t]*mult[t];}
        }
        dest[0]=(above&&below)?double(wins2)/(2*above*below):NAN;
        dest[1]=m?a/m:NAN;dest[2]=b/nt;
    }
}
