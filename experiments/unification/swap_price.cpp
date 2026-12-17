// CPU inversion of BoxSoftmax total variation. No objective or physical solver here.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

struct Item { int i; double l, h; };

extern "C" int invert(int n, int m, const double* xs, const double* as, const double* ls,
                      const double* us, const double* target, double* ys, double* info) {
    std::vector<Item> order;
    for (int row = 0; row < n; ++row) {
        const int off = row*m;
        const double *x=xs+off, *a=as+off, *lo=ls+off, *hi=us+off;
        double *y=ys+off, *report=info+3*row;
        double left=0., right=0., rem=1.;
        order.clear();
        for (int i=0; i<m; ++i) {
            y[i]=x[i];
            if (x[i]==0.) continue;
            if (!(0.<lo[i] && lo[i]<=x[i]+1e-11 && x[i]<=hi[i]+1e-11)) return 1;
            order.push_back({i, std::log(lo[i]/x[i]), std::log(hi[i]/x[i])});
            left=std::min(left,-order.back().h);
            right=std::max(right,-order.back().l);
            rem-=lo[i];
        }
        if (order.empty()) return 2;
        std::sort(order.begin(),order.end(),[&](Item i, Item j){return a[i.i]>a[j.i];});
        const double span=a[order.front().i]-a[order.back().i];
        // Pivot at the marginal score. For any multiplier the price relative to
        // this pivot is bounded, even when nearly equal scores split very late.
        double pivot=a[order.back().i];
        for (auto it: order) {
            rem-=hi[it.i]-lo[it.i];
            if (rem<=0.) { pivot=a[it.i]; break; }
        }
        if (span<=1e-14) {
            report[0]=report[1]=0.;
            report[2]=target[row]>1e-10;
            continue;
        }
        auto project = [&](double scale) {
            double l=left,h=right, price=0., tv=0.;
            for (int k=0; k<75; ++k) {
                double sum=0., live=0.;
                tv=0.;
                for (auto item: order) {
                    int i=item.i;
                    double diff=a[i]-pivot;
                    double z=(scale<0. ? (diff==0. ? 0. : std::copysign(1.e100,diff))
                                       : scale*(diff/span))-price;
                    if (z<=item.l) y[i]=lo[i];
                    else if (z>=item.h) y[i]=hi[i];
                    else { y[i]=x[i]*std::exp(z); live+=y[i]; }
                    sum+=y[i];
                    tv+=std::abs(y[i]-x[i])*.5;
                }
                if (std::abs(sum-1.)<5.e-15) break;
                if (sum>1.) l=price; else h=price;
                const double next=live>0. ? price+(sum-1.)/live : l;
                price=(next>l && next<h) ? next : .5*(l+h);
            }
            return tv;
        };
        const double want=target[row], cap=project(-1.);
        report[0]=cap;
        report[1]=-1.; // exact infinite-multiplier limit
        report[2]=want>cap+1.e-10;
        if (want<=1.e-14) {
            std::copy(x,x+m,y);
            report[1]=0.;
        } else if (want<cap-1.e-13) {
            double l=0.,h=1.;
            while (project(h)<want && h<1.e22) h*=2.;
            for (int i=0;i<65;++i) {
                double mid=.5*(l+h);
                const double tv=project(mid);
                report[1]=mid/span;
                if (std::abs(tv-want)<1.e-12) break;
                if (tv<want) l=mid; else h=mid;
            }
        }
    }
    return 0;
}
