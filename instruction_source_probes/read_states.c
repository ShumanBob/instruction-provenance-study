#include "llama.h"
#include "ggml-backend.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { WIDTH = 3840, LAYERS = 49, MAX_INPUT = 1024 };
static float states[LAYERS][WIDTH];
static int hits[LAYERS];
static bool capture(struct ggml_tensor *t, bool ask, void *unused) {
    int i = -1, layer, consumed = 0;
    if (!strcmp(t->name,"inp_scaled")) i = 0;
    else if (!strcmp(t->name,"result_norm")) i = 48;
    else if (sscanf(t->name,"l_out-%d%n",&layer,&consumed)==1 && !t->name[consumed] && layer>=0 && layer<47) i = layer+1;
    if (i<0) return false;
    if (ask) return true;
    assert(t->type==GGML_TYPE_F32 && t->ne[0]==WIDTH && t->ne[2]==1 && t->ne[3]==1);
    ggml_backend_tensor_get(t,states[i],(t->ne[1]-1)*t->nb[1],sizeof(states[i]));
    hits[i]++;
    return true;
}
int main(int argc,char **argv) {
    assert(argc==4);
    ggml_backend_load_all_from_path(getenv("P3_LIB"));
    llama_backend_init();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=99;
    struct llama_model *model=llama_model_load_from_file(argv[1],mp);
    assert(model);
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=MAX_INPUT; cp.n_batch=MAX_INPUT; cp.n_ubatch=MAX_INPUT; cp.cb_eval=capture;
    struct llama_context *ctx=llama_init_from_model(model,cp);
    assert(ctx);
    FILE *input=fopen(argv[2],"r"), *output=fopen(argv[3],"wb");
    assert(input && output);
    int n;
    llama_token ids[MAX_INPUT];
    while(fscanf(input,"%d",&n)==1) {
        assert(n>0 && n<=MAX_INPUT);
        for(int j=0;j<n;j++) assert(fscanf(input,"%d",&ids[j])==1);
        memset(hits,0,sizeof hits);
        llama_memory_clear(llama_get_memory(ctx),true);
        assert(llama_decode(ctx,llama_batch_get_one(ids,n))==0);
        llama_synchronize(ctx);
        for(int i=0;i<LAYERS;i++) {
            if(hits[i]!=1) fprintf(stderr,"Layer %d hits %d\n",i,hits[i]);
            assert(hits[i]==1);
        }
        assert(fwrite(states,sizeof states,1,output)==1);
    }
    assert(fclose(output)==0);
    fclose(input); llama_free(ctx); llama_model_free(model); llama_backend_free();
}
