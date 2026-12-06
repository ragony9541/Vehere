#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <math.h>
#include <string.h>

#define BATCH   64
#define SEQ     1
#define DMODEL  128
#define NHEAD   4
#define DHEAD   (DMODEL/NHEAD)
#define FFN     512
#define KMAXOUT 2
#define NLAYERS 3
#define NCLASS  4
#define INDIM   20
#define LR      5e-5f
#define EPS     1e-5f
#define NTOTAL  12151
#define EPOCHS  150

__constant__ float cls_weight[NCLASS] = {1.0f, 0.72f, 0.79f, 2.81f};

__global__ void k_fill(float *d, float v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = v;
}
__global__ void k_fused_pe(float *e, int B, int S, int D) {
    int b=blockIdx.x, p=blockIdx.y, d=threadIdx.x;
    if (b>=B || p>=S || d>=D) return;
    
    if (d % 2 == 0) {
        float a = (float)p / powf(10000.0f, 2.0f*(d/2)/D);
        e[b*S*D+p*D+d]   += sinf(a);
        e[b*S*D+p*D+d+1] += cosf(a);
    }
}
__global__ void k_linear(const float *x, const float *w, const float *b,
                          float *y, int N, int I, int O) {
    int n=blockIdx.x, o=threadIdx.x;
    if (n>=N||o>=O) return;
    float v=b[o];
    for (int i=0;i<I;i++) v+=x[n*I+i]*w[i*O+o];
    y[n*O+o]=v;
}
__global__ void k_maxout(const float *x, const float *w, const float *b,
                          float *y, int *mask, int N, int I, int O, int K) {
    int n=blockIdx.x, o=threadIdx.x;
    if (n>=N||o>=O) return;
    float mv=-FLT_MAX; int mk=0;
    for (int k=0;k<K;k++) {
        float v=b[k*O+o];
        for (int i=0;i<I;i++) v+=x[n*I+i]*w[k*I*O+i*O+o];
        if (v>mv){mv=v;mk=k;}
    }
    y[n*O+o]=mv; mask[n*O+o]=mk;
}
__global__ void k_mha_score(const float *Q, const float *K, const float *V,
                              float *out, int N, int NH, int DH) {
    int n=blockIdx.x, h=blockIdx.y, dh=threadIdx.x;
    if (n>=N||h>=NH||dh>=DH) return;
    out[n*NH*DH+h*DH+dh] = V[n*NH*DH+h*DH+dh];
}
__global__ void k_split_heads(const float *x, float *out, int N, int NH, int DH) {
    int n=blockIdx.x, d=threadIdx.x;
    if (n>=N||d>=NH*DH) return;
    out[n*NH*DH+(d/DH)*DH+(d%DH)] = x[n*NH*DH+d];
}
__global__ void k_merge_heads(const float *x, float *out, int N, int NH, int DH) {
    int n=blockIdx.x, d=threadIdx.x;
    if (n>=N||d>=NH*DH) return;
    out[n*NH*DH+d] = x[n*NH*DH+(d/DH)*DH+(d%DH)];
}
__global__ void k_resadd(const float *a, const float *b, float *c, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) c[i]=a[i]+b[i];
}
__global__ void k_ln(const float *x, float *y, const float *g, const float *b,
                      float *mu_out, float *var_out, int N, int D, float eps) {
    int n=blockIdx.x; if (n>=N) return;
    const float *xn=x+n*D;
    float m=0.0f; for(int i=0;i<D;i++) m+=xn[i]; m/=(float)D;
    float vv=0.0f; for(int i=0;i<D;i++){float df=xn[i]-m;vv+=df*df;} vv/=(float)D;
    if(mu_out) mu_out[n]=m; if(var_out) var_out[n]=vv;
    float inv=rsqrtf(vv+eps);
    int d=threadIdx.x;
    if(d<D) y[n*D+d]=g[d]*(xn[d]-m)*inv+b[d];
}
__global__ void k_softmax(const float *x, float *y, int N, int C) {
    int n=blockIdx.x; if(n>=N) return;
    const float *xn=x+n*C; float *yn=y+n*C;
    float mx=-FLT_MAX; for(int i=0;i<C;i++) if(xn[i]>mx) mx=xn[i];
    float s=0.0f; for(int i=0;i<C;i++){yn[i]=expf(xn[i]-mx);s+=yn[i];}
    for(int i=0;i<C;i++) yn[i]/=s;
}
__global__ void k_sigmoid(const float *x, float *y, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) y[i]=1.0f/(1.0f+expf(-x[i]));
}

__global__ void k_ce_loss(const float *p, const int *l, float *out, int N, int C) {
    int n=blockIdx.x*blockDim.x+threadIdx.x;
    if(n<N) out[n]=-cls_weight[l[n]]*logf(fmaxf(p[n*C+l[n]],1e-7f));
}
__global__ void k_bce_loss(const float *p, const float *l, float *out, int N) {
    int n=blockIdx.x*blockDim.x+threadIdx.x; if(n>=N) return;
    float pc=fmaxf(fminf(p[n],1.0f-1e-7f),1e-7f);
    out[n]=-(l[n]*logf(pc)+(1.0f-l[n])*logf(1.0f-pc));
}

__global__ void k_ce_bwd(const float *p, const int *l, float *g, int N, int C) {
    int n=blockIdx.x, c=threadIdx.x;
    if(n<N&&c<C) g[n*C+c]=cls_weight[l[n]]*(p[n*C+c]-(c==l[n]?1.0f:0.0f))/(float)N;
}
__global__ void k_bce_bwd(const float *p, const float *l, float *g, int N) {
    int n=blockIdx.x*blockDim.x+threadIdx.x; if(n>=N) return;
    float pc=fmaxf(fminf(p[n],1.0f-1e-7f),1e-7f);
    g[n]=(pc-l[n])/(float)N;
}
__global__ void k_grad_w(const float *x, const float *dy, float *dw, int N, int I, int O) {
    int ii=blockIdx.x, o=threadIdx.x;
    if(ii>=I||o>=O) return;
    float v=0.0f; for(int n=0;n<N;n++) v+=x[n*I+ii]*dy[n*O+o];
    dw[ii*O+o]=v;
}
__global__ void k_grad_b(const float *dy, float *db, int N, int O) {
    int o=blockIdx.x*blockDim.x+threadIdx.x; if(o>=O) return;
    float v=0.0f; for(int n=0;n<N;n++) v+=dy[n*O+o];
    db[o]=v;
}
__global__ void k_grad_x(const float *dy, const float *w, float *dx,
                           int N, int I, int O) {
    int n=blockIdx.x, i=threadIdx.x;
    if(n>=N||i>=I) return;
    float v=0.0f; for(int o=0;o<O;o++) v+=dy[n*O+o]*w[i*O+o];
    dx[n*I+i]=v;
}
__global__ void k_maxout_bwd_w(const float *x, const float *dy, const int *mask,
                                 float *dw, int N, int I, int O, int K) {
    int k=blockIdx.y, ii=blockIdx.x, o=threadIdx.x;
    if(k>=K||ii>=I||o>=O) return;
    float v=0.0f;
    for(int n=0;n<N;n++)
        if(mask[n*O+o]==k) v+=x[n*I+ii]*dy[n*O+o];
    dw[k*I*O+ii*O+o]=v;
}
__global__ void k_maxout_bwd_b(const float *dy, const int *mask,
                                 float *db, int N, int O, int K) {
    int k=blockIdx.y, o=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=K||o>=O) return;
    float v=0.0f;
    for(int n=0;n<N;n++) if(mask[n*O+o]==k) v+=dy[n*O+o];
    db[k*O+o]=v;
}
__global__ void k_maxout_bwd_x(const float *dy, const int *mask, const float *w,
                                 float *dx, int N, int I, int O, int K) {
    int n=blockIdx.x, i=threadIdx.x;
    if(n>=N||i>=I) return;
    float v=0.0f;
    for(int o=0;o<O;o++) {
        int k=mask[n*O+o];
        v+=dy[n*O+o]*w[k*I*O+i*O+o];
    }
    dx[n*I+i]=v;
}
__global__ void k_ln_bwd(const float *dy, const float *x,
                           const float *mu, const float *var,
                           const float *g,
                           float *dx, float *dg, float *db_ln,
                           int N, int D, float eps) {
    int n=blockIdx.x; if(n>=N) return;
    const float *xn=x+n*D, *dyn=dy+n*D;
    float m=mu[n], inv=rsqrtf(var[n]+eps);
    int d=threadIdx.x;
    if(d<D) {
        float xhat=(xn[d]-m)*inv;
        atomicAdd(&dg[d], dyn[d]*xhat);
        atomicAdd(&db_ln[d], dyn[d]);
    }
    __syncthreads();
    float sum_gdy=0.0f, sum_gdyxhat=0.0f;
    for(int i=0;i<D;i++) {
        float xhat_i=(xn[i]-m)*inv;
        sum_gdy     += g[i]*dyn[i];
        sum_gdyxhat += g[i]*dyn[i]*xhat_i;
    }
    if(d<D) {
        float xhat_d=(xn[d]-m)*inv;
        dx[n*D+d] = inv*(g[d]*dyn[d] - sum_gdy/(float)D - xhat_d*sum_gdyxhat/(float)D);
    }
}
__global__ void k_resadd_bwd(const float *dc, float *da, float *db_r, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    da[i]+=dc[i]; db_r[i]+=dc[i];
}
__global__ void k_merge_heads_bwd(const float *dout, float *dx, int N, int NH, int DH) {
    int n=blockIdx.x, d=threadIdx.x;
    if(n>=N||d>=NH*DH) return;
    dx[n*NH*DH+(d/DH)*DH+(d%DH)] += dout[n*NH*DH+d];
}
__global__ void k_split_heads_bwd(const float *dout, float *dx, int N, int NH, int DH) {
    int n=blockIdx.x, d=threadIdx.x;
    if(n>=N||d>=NH*DH) return;
    dx[n*NH*DH+d] += dout[n*NH*DH+(d/DH)*DH+(d%DH)];
}
__global__ void k_adam(float *w, float *m, float *v, const float *g,
                        float lr, float b1, float b2, float eps2,
                        float bc1, float bc2, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    float gi=g[i];
    float mi=b1*m[i]+(1.0f-b1)*gi; m[i]=mi;
    float vi=b2*v[i]+(1.0f-b2)*gi*gi; v[i]=vi;
    w[i]-=lr*(mi*bc1)/(sqrtf(vi*bc2)+eps2);
}

static void gpu_fill(float *d, float val, int n) {
    k_fill<<<(n+255)/256,256>>>(d,val,n);
}
static void xavier_init(float *w, int fi, int fo) {
    int n=fi*fo; float lim=sqrtf(6.0f/(fi+fo));
    float *h=(float*)malloc(n*sizeof(float));
    for(int i=0;i<n;i++){float r=(float)rand()/(float)RAND_MAX;h[i]=r*2.0f*lim-lim;}
    cudaMemcpy(w,h,n*sizeof(float),cudaMemcpyHostToDevice); free(h);
}
static void he_init(float *w, int fi, int n) {
    float lim=sqrtf(6.0f/fi);
    float *h=(float*)malloc(n*sizeof(float));
    for(int i=0;i<n;i++){float r=(float)rand()/(float)RAND_MAX;h[i]=r*2.0f*lim-lim;}
    cudaMemcpy(w,h,n*sizeof(float),cudaMemcpyHostToDevice); free(h);
}
static void adam_step(float *w, float *m, float *v, const float *g,
                       float lr, int *t, int n) {
    (*t)++; float b1=0.9f,b2=0.999f,eps2=1e-8f;
    float bc1=1.0f/(1.0f-powf(b1,(float)(*t)));
    float bc2=1.0f/(1.0f-powf(b2,(float)(*t)));
    k_adam<<<(n+255)/256,256>>>(w,m,v,g,lr,b1,b2,eps2,bc1,bc2,n);
}
static void gpu_zero(float *d, int n) { cudaMemset(d,0,n*sizeof(float)); }

static float *enc_wq[NLAYERS],*enc_wk[NLAYERS],*enc_wv[NLAYERS];
static float *enc_bq[NLAYERS],*enc_bk[NLAYERS],*enc_bv[NLAYERS];
static int   *enc_mq[NLAYERS],*enc_mk[NLAYERS],*enc_mv[NLAYERS];
static float *enc_Q[NLAYERS], *enc_K[NLAYERS], *enc_V[NLAYERS];
static float *enc_Qh[NLAYERS],*enc_Kh[NLAYERS],*enc_Vh[NLAYERS];
static float *enc_attn_out[NLAYERS];
static float *enc_wo[NLAYERS],*enc_bo[NLAYERS],*enc_mha[NLAYERS];
static float *enc_g1[NLAYERS],*enc_b1[NLAYERS];
static float *enc_mu1[NLAYERS],*enc_var1[NLAYERS],*enc_ln1[NLAYERS];
static float *enc_w1[NLAYERS],*enc_bb1[NLAYERS];
static float *enc_w2[NLAYERS],*enc_bb2[NLAYERS];
static int   *enc_mask1[NLAYERS],*enc_mask2[NLAYERS];
static float *enc_ffn_mid[NLAYERS],*enc_ffn_out[NLAYERS];
static float *enc_g2[NLAYERS],*enc_b2[NLAYERS];
static float *enc_mu2[NLAYERS],*enc_var2[NLAYERS],*enc_res[NLAYERS];

static float *d_enc_wq[NLAYERS],*d_enc_wk[NLAYERS],*d_enc_wv[NLAYERS];
static float *d_enc_bq[NLAYERS],*d_enc_bk[NLAYERS],*d_enc_bv[NLAYERS];
static float *d_enc_wo[NLAYERS],*d_enc_bo[NLAYERS];
static float *d_enc_g1[NLAYERS],*d_enc_b1_ln[NLAYERS];
static float *d_enc_w1[NLAYERS],*d_enc_bb1[NLAYERS];
static float *d_enc_w2[NLAYERS],*d_enc_bb2[NLAYERS];
static float *d_enc_g2[NLAYERS],*d_enc_b2_ln[NLAYERS];
static float *am_enc_wq[NLAYERS],*av_enc_wq[NLAYERS];
static float *am_enc_wk[NLAYERS],*av_enc_wk[NLAYERS];
static float *am_enc_wv[NLAYERS],*av_enc_wv[NLAYERS];
static float *am_enc_bq[NLAYERS],*av_enc_bq[NLAYERS];
static float *am_enc_bk[NLAYERS],*av_enc_bk[NLAYERS];
static float *am_enc_bv[NLAYERS],*av_enc_bv[NLAYERS];
static float *am_enc_wo[NLAYERS],*av_enc_wo[NLAYERS];
static float *am_enc_bo[NLAYERS],*av_enc_bo[NLAYERS];
static float *am_enc_g1[NLAYERS],*av_enc_g1[NLAYERS];
static float *am_enc_b1[NLAYERS],*av_enc_b1[NLAYERS];
static float *am_enc_w1[NLAYERS],*av_enc_w1[NLAYERS];
static float *am_enc_bb1[NLAYERS],*av_enc_bb1[NLAYERS];
static float *am_enc_w2[NLAYERS],*av_enc_w2[NLAYERS];
static float *am_enc_bb2[NLAYERS],*av_enc_bb2[NLAYERS];
static float *am_enc_g2[NLAYERS],*av_enc_g2[NLAYERS];
static float *am_enc_b2[NLAYERS],*av_enc_b2[NLAYERS];
static int t_enc_wq[NLAYERS]={0},t_enc_wk[NLAYERS]={0},t_enc_wv[NLAYERS]={0};
static int t_enc_bq[NLAYERS]={0},t_enc_bk[NLAYERS]={0},t_enc_bv[NLAYERS]={0};
static int t_enc_wo[NLAYERS]={0},t_enc_bo[NLAYERS]={0};
static int t_enc_g1[NLAYERS]={0},t_enc_b1[NLAYERS]={0};
static int t_enc_w1[NLAYERS]={0},t_enc_bb1[NLAYERS]={0};
static int t_enc_w2[NLAYERS]={0},t_enc_bb2[NLAYERS]={0};
static int t_enc_g2[NLAYERS]={0},t_enc_b2[NLAYERS]={0};

static float *d_layer[NLAYERS+1];
static float *d_tmp_D, *d_tmp_D2, *d_tmp_H;
static float *d_tmp_Qh, *d_tmp_Kh, *d_tmp_Vh;

static float *emb_w,*emb_b,*layer_buf[NLAYERS+1];
static float *d_emb_w,*d_emb_b;
static float *am_emb_w,*av_emb_w,*am_emb_b,*av_emb_b;
static int t_emb_w=0,t_emb_b=0;

static float *h1_w,*h1_b,*h2_w,*h2_b;
static float *logit1,*logit2,*out1,*out2;
static float *dg1,*dg2,*dw1,*db1,*dw2,*db2;
static float *a1w_m,*a1w_v,*a1b_m,*a1b_v;
static float *a2w_m,*a2w_v,*a2b_m,*a2b_v;
static int t1w=0,t1b=0,t2w=0,t2b=0;

static void encoder_fwd(int li, const float *inp, float *out) {
    int N=BATCH*SEQ, D=DMODEL, H=FFN, K=KMAXOUT, NH=NHEAD, DH=DHEAD, tot=N*D;
    k_maxout<<<N,D>>>(inp,enc_wq[li],enc_bq[li],enc_Q[li],enc_mq[li],N,D,D,K);
    k_maxout<<<N,D>>>(inp,enc_wk[li],enc_bk[li],enc_K[li],enc_mk[li],N,D,D,K);
    k_maxout<<<N,D>>>(inp,enc_wv[li],enc_bv[li],enc_V[li],enc_mv[li],N,D,D,K);
    k_split_heads<<<N,D>>>(enc_Q[li],enc_Qh[li],N,NH,DH);
    k_split_heads<<<N,D>>>(enc_K[li],enc_Kh[li],N,NH,DH);
    k_split_heads<<<N,D>>>(enc_V[li],enc_Vh[li],N,NH,DH);
    k_mha_score<<<dim3(N,NH),DH>>>(enc_Qh[li],enc_Kh[li],enc_Vh[li],enc_attn_out[li],N,NH,DH);
    k_merge_heads<<<N,D>>>(enc_attn_out[li],enc_Q[li],N,NH,DH);
    k_linear<<<N,D>>>(enc_Q[li],enc_wo[li],enc_bo[li],enc_mha[li],N,D,D);
    k_resadd<<<(tot+255)/256,256>>>(inp,enc_mha[li],enc_res[li],tot);
    k_ln<<<N,D>>>(enc_res[li],enc_ln1[li],enc_g1[li],enc_b1[li],enc_mu1[li],enc_var1[li],N,D,EPS);
    k_maxout<<<N,H>>>(enc_ln1[li],enc_w1[li],enc_bb1[li],enc_ffn_mid[li],enc_mask1[li],N,D,H,K);
    k_maxout<<<N,D>>>(enc_ffn_mid[li],enc_w2[li],enc_bb2[li],enc_ffn_out[li],enc_mask2[li],N,H,D,K);
    k_resadd<<<(tot+255)/256,256>>>(enc_ln1[li],enc_ffn_out[li],enc_res[li],tot);
    k_ln<<<N,D>>>(enc_res[li],out,enc_g2[li],enc_b2[li],enc_mu2[li],enc_var2[li],N,D,EPS);
}

static void model_fwd(const float *inp) {
    int B=BATCH, D=DMODEL, N=BATCH*SEQ, C=NCLASS;
    k_linear<<<N,D>>>(inp,emb_w,emb_b,layer_buf[0],N,INDIM,D);
    k_fused_pe<<<dim3(BATCH,SEQ),D>>>(layer_buf[0], BATCH, SEQ, D);
    for(int li=0;li<NLAYERS;li++) encoder_fwd(li,layer_buf[li],layer_buf[li+1]);
    float *cls=layer_buf[NLAYERS];
    k_linear<<<B,C>>>(cls,h1_w,h1_b,logit1,B,D,C);
    k_softmax<<<B,1>>>(logit1,out1,B,C);
    k_linear<<<B,1>>>(cls,h2_w,h2_b,logit2,B,D,1);
    k_sigmoid<<<(B+255)/256,256>>>(logit2,out2,B);
}

static void encoder_bwd(int li, const float *inp, float *d_out, float *d_inp) {
    int N=BATCH*SEQ, D=DMODEL, H=FFN, K=KMAXOUT, NH=NHEAD, DH=DHEAD, tot=N*D;

    gpu_zero(d_enc_g2[li],D); gpu_zero(d_enc_b2_ln[li],D); gpu_zero(d_tmp_D,N*D);
    k_ln_bwd<<<N,D>>>(d_out, enc_res[li], enc_mu2[li], enc_var2[li],
                       enc_g2[li], d_tmp_D, d_enc_g2[li], d_enc_b2_ln[li], N, D, EPS);
    cudaMemcpy(d_tmp_D2, d_tmp_D, N*D*sizeof(float), cudaMemcpyDeviceToDevice);

    gpu_zero(d_enc_w2[li], K*H*D); gpu_zero(d_enc_bb2[li], K*D); gpu_zero(d_tmp_H, N*H);
    k_maxout_bwd_w<<<dim3(H,K),D>>>(enc_ffn_mid[li],d_tmp_D2,enc_mask2[li],d_enc_w2[li],N,H,D,K);
    k_maxout_bwd_b<<<dim3((D+31)/32,K),32>>>(d_tmp_D2,enc_mask2[li],d_enc_bb2[li],N,D,K);
    k_maxout_bwd_x<<<N,H>>>(d_tmp_D2,enc_mask2[li],enc_w2[li],d_tmp_H,N,H,D,K);

    gpu_zero(d_enc_w1[li], K*D*H); gpu_zero(d_enc_bb1[li], K*H);
    gpu_zero(d_tmp_D2, N*D);
    k_maxout_bwd_w<<<dim3(D,K),H>>>(enc_ln1[li],d_tmp_H,enc_mask1[li],d_enc_w1[li],N,D,H,K);
    k_maxout_bwd_b<<<dim3((H+31)/32,K),32>>>(d_tmp_H,enc_mask1[li],d_enc_bb1[li],N,H,K);
    k_maxout_bwd_x<<<N,D>>>(d_tmp_H,enc_mask1[li],enc_w1[li],d_tmp_D2,N,D,H,K);
    k_resadd<<<(tot+255)/256,256>>>(d_tmp_D,d_tmp_D2,d_tmp_D,tot);

    gpu_zero(d_enc_g1[li],D); gpu_zero(d_enc_b1_ln[li],D); gpu_zero(d_tmp_D2,N*D);
    k_ln_bwd<<<N,D>>>(d_tmp_D, enc_res[li], enc_mu1[li], enc_var1[li],
                       enc_g1[li], d_tmp_D2, d_enc_g1[li], d_enc_b1_ln[li], N, D, EPS);

    k_resadd<<<(tot+255)/256,256>>>(d_inp,d_tmp_D2,d_inp,tot);
    cudaMemcpy(d_tmp_D, d_tmp_D2, N*D*sizeof(float), cudaMemcpyDeviceToDevice);

    gpu_zero(d_enc_wo[li],D*D); gpu_zero(d_enc_bo[li],D);
    k_grad_w<<<D,D>>>(enc_Q[li],d_tmp_D,d_enc_wo[li],N,D,D);
    k_grad_b<<<1,D>>>(d_tmp_D,d_enc_bo[li],N,D);
    gpu_zero(d_tmp_D2,N*D);
    k_grad_x<<<N,D>>>(d_tmp_D,enc_wo[li],d_tmp_D2,N,D,D);

    gpu_zero(d_tmp_Vh,N*NH*DH);
    k_merge_heads_bwd<<<N,D>>>(d_tmp_D2,d_tmp_Vh,N,NH,DH);

    gpu_zero(d_tmp_D,N*D);
    k_split_heads_bwd<<<N,D>>>(d_tmp_Vh,d_tmp_D,N,NH,DH);

    gpu_zero(d_enc_wv[li],K*D*D); gpu_zero(d_enc_bv[li],K*D);
    k_maxout_bwd_w<<<dim3(D,K),D>>>(inp,d_tmp_D,enc_mv[li],d_enc_wv[li],N,D,D,K);
    k_maxout_bwd_b<<<dim3((D+31)/32,K),32>>>(d_tmp_D,enc_mv[li],d_enc_bv[li],N,D,K);
    gpu_zero(d_tmp_D2,N*D);
    k_maxout_bwd_x<<<N,D>>>(d_tmp_D,enc_mv[li],enc_wv[li],d_tmp_D2,N,D,D,K);
    k_resadd<<<(tot+255)/256,256>>>(d_inp,d_tmp_D2,d_inp,tot);

    gpu_zero(d_enc_wq[li],K*D*D); gpu_zero(d_enc_bq[li],K*D);
    gpu_zero(d_enc_wk[li],K*D*D); gpu_zero(d_enc_bk[li],K*D);
}

#define MALLOC_ZERO(ptr,n) do { cudaMalloc(&(ptr),(n)*sizeof(float)); cudaMemset((ptr),0,(n)*sizeof(float)); } while(0);

static void init_weights(void) {
    int N=BATCH*SEQ, D=DMODEL, H=FFN, K=KMAXOUT, C=NCLASS, B=BATCH, NH=NHEAD, DH=DHEAD;

    cudaMalloc(&emb_w,INDIM*D*sizeof(float)); xavier_init(emb_w,INDIM,D);
    cudaMalloc(&emb_b,D*sizeof(float));        gpu_fill(emb_b,0.0f,D);   
    MALLOC_ZERO(d_emb_w,INDIM*D) MALLOC_ZERO(d_emb_b,D)
    MALLOC_ZERO(am_emb_w,INDIM*D) MALLOC_ZERO(av_emb_w,INDIM*D)
    MALLOC_ZERO(am_emb_b,D)       MALLOC_ZERO(av_emb_b,D)

    for(int li=0;li<=NLAYERS;li++) cudaMalloc(&layer_buf[li],N*D*sizeof(float));
    for(int li=0;li<=NLAYERS;li++) MALLOC_ZERO(d_layer[li],N*D)

    MALLOC_ZERO(d_tmp_D,  N*D)
    MALLOC_ZERO(d_tmp_D2, N*D)
    MALLOC_ZERO(d_tmp_H,  N*H)
    MALLOC_ZERO(d_tmp_Qh, N*NH*DH)
    MALLOC_ZERO(d_tmp_Kh, N*NH*DH)
    MALLOC_ZERO(d_tmp_Vh, N*NH*DH)

    for(int li=0;li<NLAYERS;li++){
        cudaMalloc(&enc_wq[li],K*D*D*sizeof(float)); he_init(enc_wq[li],D,K*D*D);
        cudaMalloc(&enc_wk[li],K*D*D*sizeof(float)); he_init(enc_wk[li],D,K*D*D);
        cudaMalloc(&enc_wv[li],K*D*D*sizeof(float)); he_init(enc_wv[li],D,K*D*D);
        cudaMalloc(&enc_bq[li],K*D*sizeof(float));   gpu_fill(enc_bq[li],0.0f,K*D);
        cudaMalloc(&enc_bk[li],K*D*sizeof(float));   gpu_fill(enc_bk[li],0.0f,K*D);
        cudaMalloc(&enc_bv[li],K*D*sizeof(float));   gpu_fill(enc_bv[li],0.0f,K*D);
        cudaMalloc(&enc_mq[li],N*D*sizeof(int));
        cudaMalloc(&enc_mk[li],N*D*sizeof(int));
        cudaMalloc(&enc_mv[li],N*D*sizeof(int));
        cudaMalloc(&enc_Q[li],N*D*sizeof(float));
        cudaMalloc(&enc_K[li],N*D*sizeof(float));
        cudaMalloc(&enc_V[li],N*D*sizeof(float));
        cudaMalloc(&enc_Qh[li],N*NH*DH*sizeof(float));
        cudaMalloc(&enc_Kh[li],N*NH*DH*sizeof(float));
        cudaMalloc(&enc_Vh[li],N*NH*DH*sizeof(float));
        cudaMalloc(&enc_attn_out[li],N*NH*DH*sizeof(float));
        cudaMalloc(&enc_wo[li],D*D*sizeof(float)); xavier_init(enc_wo[li],D,D);
        cudaMalloc(&enc_bo[li],D*sizeof(float));   gpu_fill(enc_bo[li],0.0f,D);
        cudaMalloc(&enc_mha[li],N*D*sizeof(float));
        cudaMalloc(&enc_g1[li],D*sizeof(float));   gpu_fill(enc_g1[li],1.0f,D);
        cudaMalloc(&enc_b1[li],D*sizeof(float));   gpu_fill(enc_b1[li],0.0f,D);
        cudaMalloc(&enc_mu1[li],N*sizeof(float));
        cudaMalloc(&enc_var1[li],N*sizeof(float));
        cudaMalloc(&enc_ln1[li],N*D*sizeof(float));
        cudaMalloc(&enc_w1[li],K*D*H*sizeof(float)); he_init(enc_w1[li],D,K*D*H);
        cudaMalloc(&enc_bb1[li],K*H*sizeof(float));  gpu_fill(enc_bb1[li],0.0f,K*H);
        cudaMalloc(&enc_w2[li],K*H*D*sizeof(float)); he_init(enc_w2[li],H,K*H*D);
        cudaMalloc(&enc_bb2[li],K*D*sizeof(float));  gpu_fill(enc_bb2[li],0.0f,K*D);
        cudaMalloc(&enc_mask1[li],N*H*sizeof(int));
        cudaMalloc(&enc_mask2[li],N*D*sizeof(int));
        cudaMalloc(&enc_ffn_mid[li],N*H*sizeof(float));
        cudaMalloc(&enc_ffn_out[li],N*D*sizeof(float));
        cudaMalloc(&enc_g2[li],D*sizeof(float));   gpu_fill(enc_g2[li],1.0f,D);
        cudaMalloc(&enc_b2[li],D*sizeof(float));   gpu_fill(enc_b2[li],0.0f,D);
        cudaMalloc(&enc_mu2[li],N*sizeof(float));
        cudaMalloc(&enc_var2[li],N*sizeof(float));
        cudaMalloc(&enc_res[li],N*D*sizeof(float));

        MALLOC_ZERO(d_enc_wq[li],K*D*D) MALLOC_ZERO(d_enc_wk[li],K*D*D) MALLOC_ZERO(d_enc_wv[li],K*D*D)
        MALLOC_ZERO(d_enc_bq[li],K*D)   MALLOC_ZERO(d_enc_bk[li],K*D)   MALLOC_ZERO(d_enc_bv[li],K*D)
        MALLOC_ZERO(d_enc_wo[li],D*D)   MALLOC_ZERO(d_enc_bo[li],D)
        MALLOC_ZERO(d_enc_g1[li],D)     MALLOC_ZERO(d_enc_b1_ln[li],D)
        MALLOC_ZERO(d_enc_w1[li],K*D*H) MALLOC_ZERO(d_enc_bb1[li],K*H)
        MALLOC_ZERO(d_enc_w2[li],K*H*D) MALLOC_ZERO(d_enc_bb2[li],K*D)
        MALLOC_ZERO(d_enc_g2[li],D)     MALLOC_ZERO(d_enc_b2_ln[li],D)

        MALLOC_ZERO(am_enc_wq[li],K*D*D) MALLOC_ZERO(av_enc_wq[li],K*D*D)
        MALLOC_ZERO(am_enc_wk[li],K*D*D) MALLOC_ZERO(av_enc_wk[li],K*D*D)
        MALLOC_ZERO(am_enc_wv[li],K*D*D) MALLOC_ZERO(av_enc_wv[li],K*D*D)
        MALLOC_ZERO(am_enc_bq[li],K*D)   MALLOC_ZERO(av_enc_bq[li],K*D)
        MALLOC_ZERO(am_enc_bk[li],K*D)   MALLOC_ZERO(av_enc_bk[li],K*D)
        MALLOC_ZERO(am_enc_bv[li],K*D)   MALLOC_ZERO(av_enc_bv[li],K*D)
        MALLOC_ZERO(am_enc_wo[li],D*D)   MALLOC_ZERO(av_enc_wo[li],D*D)
        MALLOC_ZERO(am_enc_bo[li],D)     MALLOC_ZERO(av_enc_bo[li],D)
        MALLOC_ZERO(am_enc_g1[li],D)     MALLOC_ZERO(av_enc_g1[li],D)
        MALLOC_ZERO(am_enc_b1[li],D)     MALLOC_ZERO(av_enc_b1[li],D)
        MALLOC_ZERO(am_enc_w1[li],K*D*H) MALLOC_ZERO(av_enc_w1[li],K*D*H)
        MALLOC_ZERO(am_enc_bb1[li],K*H)  MALLOC_ZERO(av_enc_bb1[li],K*H)
        MALLOC_ZERO(am_enc_w2[li],K*H*D) MALLOC_ZERO(av_enc_w2[li],K*H*D)
        MALLOC_ZERO(am_enc_bb2[li],K*D)  MALLOC_ZERO(av_enc_bb2[li],K*D)
        MALLOC_ZERO(am_enc_g2[li],D)     MALLOC_ZERO(av_enc_g2[li],D)
        MALLOC_ZERO(am_enc_b2[li],D)     MALLOC_ZERO(av_enc_b2[li],D)
    }

    cudaMalloc(&h1_w,D*C*sizeof(float)); xavier_init(h1_w,D,C);
    cudaMalloc(&h1_b,C*sizeof(float));   gpu_fill(h1_b,0.0f,C);
    cudaMalloc(&h2_w,D*sizeof(float));   xavier_init(h2_w,D,1);
    cudaMalloc(&h2_b,sizeof(float));     gpu_fill(h2_b,0.0f,1);
    cudaMalloc(&logit1,B*C*sizeof(float)); cudaMalloc(&logit2,B*sizeof(float));
    cudaMalloc(&out1,B*C*sizeof(float));   cudaMalloc(&out2,B*sizeof(float));
    MALLOC_ZERO(dg1,B*C) MALLOC_ZERO(dg2,B)
    MALLOC_ZERO(dw1,D*C) MALLOC_ZERO(db1,C)
    MALLOC_ZERO(dw2,D)   MALLOC_ZERO(db2,1)
    MALLOC_ZERO(a1w_m,D*C) MALLOC_ZERO(a1w_v,D*C)
    MALLOC_ZERO(a1b_m,C)   MALLOC_ZERO(a1b_v,C)
    MALLOC_ZERO(a2w_m,D)   MALLOC_ZERO(a2w_v,D)
    MALLOC_ZERO(a2b_m,1)   MALLOC_ZERO(a2b_v,1)
}

int main(void) {
    int B=BATCH, C=NCLASS, D=DMODEL, N=BATCH*SEQ;
    srand(42);
    printf("=== Transformer Full Backprop (Maxout MHA + FFN) ===\n");
    printf("B=%d D=%d FFN=%d K=%d L=%d C=%d NH=%d DH=%d\n",
           BATCH,DMODEL,FFN,KMAXOUT,NLAYERS,NCLASS,NHEAD,DHEAD);

    float *hX =(float*)malloc((size_t)NTOTAL*SEQ*INDIM*sizeof(float));
    int   *hy1=(int  *)malloc((size_t)NTOTAL*sizeof(int));
    float *hy2=(float*)malloc((size_t)NTOTAL*sizeof(float));
    FILE *fp;
    fp=fopen("data_X.bin","rb");  if(!fp){printf("data_X.bin\n");return 1;}
    fread(hX, sizeof(float),NTOTAL*SEQ*INDIM,fp); fclose(fp);
    fp=fopen("data_y1.bin","rb"); if(!fp){printf("data_y1.bin\n");return 1;}
    fread(hy1,sizeof(int),  NTOTAL,fp); fclose(fp);
    fp=fopen("data_y2.bin","rb"); if(!fp){printf("data_y2.bin\n");return 1;}
    fread(hy2,sizeof(float),NTOTAL,fp); fclose(fp);

    float *dX; cudaMalloc(&dX,(size_t)NTOTAL*SEQ*INDIM*sizeof(float));
    int  *dy1; cudaMalloc(&dy1,(size_t)NTOTAL*sizeof(int));
    float*dy2; cudaMalloc(&dy2,(size_t)NTOTAL*sizeof(float));
    cudaMemcpy(dX, hX, (size_t)NTOTAL*SEQ*INDIM*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(dy1,hy1,(size_t)NTOTAL*sizeof(int),cudaMemcpyHostToDevice);
    cudaMemcpy(dy2,hy2,(size_t)NTOTAL*sizeof(float),cudaMemcpyHostToDevice);
    free(hX); free(hy1); free(hy2);

    init_weights();

    int NTRAIN   = (int)(NTOTAL * 0.8f);
    int NVAL     = NTOTAL - NTRAIN;
    int NB_TRAIN = NTRAIN / B;
    int NB_VAL   = NVAL   / B;

    float *dl1,*dl2; cudaMalloc(&dl1,B*sizeof(float)); cudaMalloc(&dl2,B*sizeof(float));
    float hl1[BATCH],hl2[BATCH];

    float best_score = FLT_MAX;
    int   best_epoch = 0;

    float *hOut1 = (float*)malloc(B*NCLASS*sizeof(float));
    float *hOut2 = (float*)malloc(B*sizeof(float));
    float  hY2[BATCH];
    int    hLabel[BATCH];

    printf("Training: epochs=%d  train_batches=%d  val_batches=%d\n\n",
           EPOCHS, NB_TRAIN, NB_VAL);

    for(int ep=0;ep<EPOCHS;ep++){
        float ep_loss=0.0f;

        for(int bat=0;bat<NB_TRAIN;bat++){
            int off=bat*B;
            const float *bX=dX+off*SEQ*INDIM;

            model_fwd(bX);

            k_ce_loss <<<(B+255)/256,256>>>(out1,dy1+off,dl1,B,C);
            k_bce_loss<<<(B+255)/256,256>>>(out2,dy2+off,dl2,B);
            cudaMemcpy(hl1,dl1,B*sizeof(float),cudaMemcpyDeviceToHost);
            cudaMemcpy(hl2,dl2,B*sizeof(float),cudaMemcpyDeviceToHost);
            float loss=0.0f;
            for(int i=0;i<B;i++) loss+=hl1[i]+hl2[i];
            loss/=(float)B; ep_loss+=loss;

            k_ce_bwd <<<B,C>>>(out1,dy1+off,dg1,B,C);
            k_bce_bwd<<<(B+255)/256,256>>>(out2,dy2+off,dg2,B);
            float *cls=layer_buf[NLAYERS];

            k_grad_w<<<D,C>>>(cls,dg1,dw1,B,D,C);
            k_grad_b<<<1,C>>>(dg1,db1,B,C);
            k_grad_w<<<D,1>>>(cls,dg2,dw2,B,D,1);
            k_grad_b<<<1,1>>>(dg2,db2,B,1);

            adam_step(h1_w,a1w_m,a1w_v,dw1,LR,&t1w,D*C);
            adam_step(h1_b,a1b_m,a1b_v,db1,LR,&t1b,C);
            adam_step(h2_w,a2w_m,a2w_v,dw2,LR,&t2w,D);
            adam_step(h2_b,a2b_m,a2b_v,db2,LR,&t2b,1);

            gpu_zero(d_layer[NLAYERS], N*D);
            k_grad_x<<<N,D>>>(dg1,h1_w,d_layer[NLAYERS],N,D,C);
            {
                float *tmp_dx; cudaMalloc(&tmp_dx,N*D*sizeof(float));
                k_grad_x<<<N,1>>>(dg2,h2_w,tmp_dx,N,D,1);
                k_resadd<<<(N*D+255)/256,256>>>(d_layer[NLAYERS],tmp_dx,d_layer[NLAYERS],N*D);
                cudaFree(tmp_dx);
            }

            for(int li=NLAYERS-1;li>=0;li--){
                gpu_zero(d_layer[li],N*D);
                encoder_bwd(li, layer_buf[li], d_layer[li+1], d_layer[li]);

                adam_step(enc_wv[li],am_enc_wv[li],av_enc_wv[li],d_enc_wv[li],LR,&t_enc_wv[li],KMAXOUT*D*D);
                adam_step(enc_bv[li],am_enc_bv[li],av_enc_bv[li],d_enc_bv[li],LR,&t_enc_bv[li],KMAXOUT*D);
                adam_step(enc_wo[li],am_enc_wo[li],av_enc_wo[li],d_enc_wo[li],LR,&t_enc_wo[li],D*D);
                adam_step(enc_bo[li],am_enc_bo[li],av_enc_bo[li],d_enc_bo[li],LR,&t_enc_bo[li],D);
                adam_step(enc_g1[li],am_enc_g1[li],av_enc_g1[li],d_enc_g1[li],LR,&t_enc_g1[li],D);
                adam_step(enc_b1[li],am_enc_b1[li],av_enc_b1[li],d_enc_b1_ln[li],LR,&t_enc_b1[li],D);
                adam_step(enc_w1[li],am_enc_w1[li],av_enc_w1[li],d_enc_w1[li],LR,&t_enc_w1[li],KMAXOUT*D*FFN);
                adam_step(enc_bb1[li],am_enc_bb1[li],av_enc_bb1[li],d_enc_bb1[li],LR,&t_enc_bb1[li],KMAXOUT*FFN);
                adam_step(enc_w2[li],am_enc_w2[li],av_enc_w2[li],d_enc_w2[li],LR,&t_enc_w2[li],KMAXOUT*FFN*D);
                adam_step(enc_bb2[li],am_enc_bb2[li],av_enc_bb2[li],d_enc_bb2[li],LR,&t_enc_bb2[li],KMAXOUT*D);
                adam_step(enc_g2[li],am_enc_g2[li],av_enc_g2[li],d_enc_g2[li],LR,&t_enc_g2[li],D);
                adam_step(enc_b2[li],am_enc_b2[li],av_enc_b2[li],d_enc_b2_ln[li],LR,&t_enc_b2[li],D);
            }

            gpu_zero(d_emb_w,INDIM*D); gpu_zero(d_emb_b,D);
            k_grad_w<<<INDIM,D>>>(bX,d_layer[0],d_emb_w,N,INDIM,D);
            k_grad_b<<<1,D>>>(d_layer[0],d_emb_b,N,D);
            adam_step(emb_w,am_emb_w,av_emb_w,d_emb_w,LR,&t_emb_w,INDIM*D);
            adam_step(emb_b,am_emb_b,av_emb_b,d_emb_b,LR,&t_emb_b,D);
        }
        ep_loss /= (float)NB_TRAIN;

        float val_ce=0.0f, val_bce=0.0f, val_mse=0.0f;
        int   val_correct=0;
        int   conf[NCLASS][NCLASS];
        memset(conf, 0, sizeof(conf));

        for(int bat=0;bat<NB_VAL;bat++){
            int off = NTRAIN + bat*B;
            model_fwd(dX + (size_t)off*SEQ*INDIM);

            k_ce_loss<<<(B+255)/256,256>>>(out1, dy1+off, dl1, B, C);
            cudaMemcpy(hl1,    dl1,  B*sizeof(float),        cudaMemcpyDeviceToHost);
            cudaMemcpy(hOut1,  out1, B*NCLASS*sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(hLabel, dy1+off, B*sizeof(int),       cudaMemcpyDeviceToHost);
            for(int i=0;i<B;i++){
                val_ce += hl1[i];
                int pred=0;
                for(int c=1;c<NCLASS;c++)
                    if(hOut1[i*NCLASS+c] > hOut1[i*NCLASS+pred]) pred=c;
                if(pred==hLabel[i]) val_correct++;
                conf[hLabel[i]][pred]++;
            }

            k_bce_loss<<<(B+255)/256,256>>>(out2, dy2+off, dl2, B);
            cudaMemcpy(hl2,   dl2,     B*sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(hOut2, out2,    B*sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(hY2,   dy2+off, B*sizeof(float), cudaMemcpyDeviceToHost);
            for(int i=0;i<B;i++){
                val_bce += hl2[i];
                float d = hOut2[i] - hY2[i];
                val_mse += d*d;
            }
        }

        int val_total = NB_VAL * B;
        val_ce  /= (float)val_total;
        val_bce /= (float)val_total;
        val_mse /= (float)val_total;
        float val_rmse = sqrtf(val_mse);
        float val_acc  = 100.0f * (float)val_correct / (float)val_total;

        float macro_f1 = 0.0f;
        for(int c=0;c<NCLASS;c++){
            int tp=conf[c][c], fp=0, fn=0;
            for(int j=0;j<NCLASS;j++) if(j!=c){ fp+=conf[j][c]; fn+=conf[c][j]; }
            float prec = (tp+fp>0) ? (float)tp/(tp+fp) : 0.0f;
            float rec  = (tp+fn>0) ? (float)tp/(tp+fn) : 0.0f;
            float f1c  = (prec+rec>0) ? 2.0f*prec*rec/(prec+rec) : 0.0f;
            macro_f1  += f1c;
        }
        macro_f1 /= (float)NCLASS;

        printf("Epoch [%3d/%d] Train: %.4f | Val CE: %.4f  BCE: %.4f  MSE: %.4f  RMSE: %.4f  Acc: %.2f%%  F1: %.4f\n",
               ep+1, EPOCHS, ep_loss,
               val_ce, val_bce, val_mse, val_rmse, val_acc, macro_f1);

        float score = (val_ce  * 1.0f)
                    + (val_bce * 0.5f)
                    + (val_mse * 2.0f)
                    - (val_acc / 100.0f * 2.0f)
                    - (macro_f1 * 1.5f);

        if(score < best_score){
            best_score = score;
            best_epoch = ep+1;

            float *tmp_ckpt=(float*)malloc(KMAXOUT*FFN*DMODEL*sizeof(float));
            FILE *fc;
            #define SAVECK(fname,ptr,n) \
                fc=fopen(fname,"wb"); \
                cudaMemcpy(tmp_ckpt,ptr,(n)*sizeof(float),cudaMemcpyDeviceToHost); \
                fwrite(tmp_ckpt,sizeof(float),(n),fc); fclose(fc);
            SAVECK("best_emb_w.bin", emb_w, INDIM*DMODEL)
            SAVECK("best_emb_b.bin", emb_b, DMODEL)
            SAVECK("best_h1_w.bin",  h1_w,  DMODEL*NCLASS)
            SAVECK("best_h1_b.bin",  h1_b,  NCLASS)
            SAVECK("best_h2_w.bin",  h2_w,  DMODEL)
            SAVECK("best_h2_b.bin",  h2_b,  1)
            {
                char fname[64];
                for (int li = 0; li < NLAYERS; li++) {
                    #define SAVECK_L(prefix, ptr, n) \
                    snprintf(fname, sizeof(fname), "best_enc%d_" prefix ".bin", li); \
                    fc=fopen(fname,"wb"); \
                    cudaMemcpy(tmp_ckpt,ptr,(n)*sizeof(float),cudaMemcpyDeviceToHost); \
                    fwrite(tmp_ckpt,sizeof(float),(n),fc); fclose(fc);

                SAVECK_L("wq", enc_wq[li], KMAXOUT*DMODEL*DMODEL)
                SAVECK_L("wk", enc_wk[li], KMAXOUT*DMODEL*DMODEL)
                SAVECK_L("wv", enc_wv[li], KMAXOUT*DMODEL*DMODEL)
                SAVECK_L("bq", enc_bq[li], KMAXOUT*DMODEL)
                SAVECK_L("bk", enc_bk[li], KMAXOUT*DMODEL)
                SAVECK_L("bv", enc_bv[li], KMAXOUT*DMODEL)
                SAVECK_L("wo", enc_wo[li], DMODEL*DMODEL)
                SAVECK_L("bo", enc_bo[li], DMODEL)
                SAVECK_L("g1", enc_g1[li], DMODEL)
                SAVECK_L("b1", enc_b1[li], DMODEL)
                SAVECK_L("w1", enc_w1[li], KMAXOUT*DMODEL*FFN)
                SAVECK_L("bb1",enc_bb1[li],KMAXOUT*FFN)
                SAVECK_L("w2", enc_w2[li], KMAXOUT*FFN*DMODEL)
                SAVECK_L("bb2",enc_bb2[li],KMAXOUT*DMODEL)
                SAVECK_L("g2", enc_g2[li], DMODEL)
                SAVECK_L("b2", enc_b2[li], DMODEL)
                #undef SAVECK_L
                }
            }
            free(tmp_ckpt);

            printf("  >>> Best saved! epoch=%d  score=%.4f  Acc=%.2f%%  F1=%.4f  CE=%.4f\n",
                   best_epoch, best_score, val_acc, macro_f1, val_ce);
        }

    }

    free(hOut1); free(hOut2);

    printf("\n=== Training Done ===\n");
    printf("Best checkpoint: epoch=%d  score=%.4f\n", best_epoch, best_score);

    {
        float *tmp=(float*)malloc(KMAXOUT*FFN*DMODEL*sizeof(float));
        FILE *fw;
        #define SAVE(fname,ptr,n) \
            fw=fopen(fname,"wb"); \
            cudaMemcpy(tmp,ptr,(n)*sizeof(float),cudaMemcpyDeviceToHost); \
            fwrite(tmp,sizeof(float),(n),fw); fclose(fw); \
            printf("saved: %s\n",fname);
        SAVE("w_emb_w.bin", emb_w, INDIM*DMODEL)
        SAVE("w_emb_b.bin", emb_b, DMODEL)
        SAVE("w_h1_w.bin",  h1_w,  DMODEL*NCLASS)
        SAVE("w_h1_b.bin",  h1_b,  NCLASS)
        SAVE("w_h2_w.bin",  h2_w,  DMODEL)
        SAVE("w_h2_b.bin",  h2_b,  1)
        {
        char fname[64];
        for (int li = 0; li < NLAYERS; li++) {
            #define SAVE_L(prefix, ptr, n) \
                snprintf(fname, sizeof(fname), "w_enc%d_" prefix ".bin", li); \
                fw=fopen(fname,"wb"); \
                cudaMemcpy(tmp,ptr,(n)*sizeof(float),cudaMemcpyDeviceToHost); \
                fwrite(tmp,sizeof(float),(n),fw); fclose(fw);

            SAVE_L("wq", enc_wq[li], KMAXOUT*DMODEL*DMODEL)
            SAVE_L("wk", enc_wk[li], KMAXOUT*DMODEL*DMODEL)
            SAVE_L("wv", enc_wv[li], KMAXOUT*DMODEL*DMODEL)
            SAVE_L("bq", enc_bq[li], KMAXOUT*DMODEL)
            SAVE_L("bk", enc_bk[li], KMAXOUT*DMODEL)
            SAVE_L("bv", enc_bv[li], KMAXOUT*DMODEL)
            SAVE_L("wo", enc_wo[li], DMODEL*DMODEL)
            SAVE_L("bo", enc_bo[li], DMODEL)
            SAVE_L("g1", enc_g1[li], DMODEL)
            SAVE_L("b1", enc_b1[li], DMODEL)
            SAVE_L("w1", enc_w1[li], KMAXOUT*DMODEL*FFN)
            SAVE_L("bb1",enc_bb1[li],KMAXOUT*FFN)
            SAVE_L("w2", enc_w2[li], KMAXOUT*FFN*DMODEL)
            SAVE_L("bb2",enc_bb2[li],KMAXOUT*DMODEL)
            SAVE_L("g2", enc_g2[li], DMODEL)
            SAVE_L("b2", enc_b2[li], DMODEL)
            #undef SAVE_L
            }
        }
        free(tmp);
        printf("Save done!\n");
    }

    printf("\nDone!\n");
    return 0;
}
