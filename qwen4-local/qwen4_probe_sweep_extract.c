// Qwen4 layer-input diagnostics on short synthetic prompts. See the accompanying protocol.
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "llama.h"
#define LOAD(lib, name) __typeof__(&name) p_##name = (__typeof__(&name))GetProcAddress(lib, #name); if (!p_##name) {fprintf(stderr,"missing %s\n", #name); return 2;}
int main(int argc, char **argv) {
 if(argc!=4){fprintf(stderr,"usage: extractor MODEL TOKEN_LINES OUTPUT_F32\n");return 2;}
 SetDllDirectoryA("qwen4-local/runtime"); HMODULE gg=LoadLibraryA("ggml.dll"),base=LoadLibraryA("ggml-base.dll"),ll=LoadLibraryA("llama.dll"); if(!gg||!ll)return 2;
 LOAD(gg,ggml_backend_load) LOAD(base,ggml_backend_cpu_buffer_type) LOAD(ll,llama_backend_init) LOAD(ll,llama_model_default_params)
 LOAD(ll,llama_context_default_params) LOAD(ll,llama_model_load_from_file) LOAD(ll,llama_init_from_model)
 LOAD(ll,llama_set_embeddings_layer_inp) LOAD(ll,llama_get_embeddings_layer_inp) LOAD(ll,llama_model_n_embd) LOAD(ll,llama_model_n_layer)
 LOAD(ll,llama_model_get_vocab) LOAD(ll,llama_tokenize) LOAD(ll,llama_get_memory) LOAD(ll,llama_memory_clear)
 LOAD(ll,llama_batch_get_one) LOAD(ll,llama_decode) LOAD(ll,llama_free) LOAD(ll,llama_model_free)
 char cpu[MAX_PATH]; GetFullPathNameA("qwen4-local/runtime/ggml-cpu-alderlake.dll",MAX_PATH,cpu,NULL);
 if(!p_ggml_backend_load(cpu))return 2; char gpu[MAX_PATH]; GetFullPathNameA("qwen4-local/runtime/ggml-cuda.dll",MAX_PATH,gpu,NULL); if(!p_ggml_backend_load(gpu))return 2; p_llama_backend_init();
 struct llama_model_params mp=p_llama_model_default_params();struct llama_model_tensor_buft_override overrides[]={{"\\.ffn_(up|down|gate|gate_up)_(ch|)exps",p_ggml_backend_cpu_buffer_type()},{"per_layer_token_embd",p_ggml_backend_cpu_buffer_type()},{"token_embd.weight",p_ggml_backend_cpu_buffer_type()},{NULL,NULL}}; mp.tensor_buft_overrides=overrides; mp.n_gpu_layers=99;
 struct llama_model *m=p_llama_model_load_from_file(argv[1],mp);if(!m)return 3;
 struct llama_context_params cp=p_llama_context_default_params(); cp.moe_cache_size=512ULL*1024*1024; cp.moe_cache_cpu_share=0.90f; cp.n_ctx=2048;cp.n_batch=1024;cp.n_ubatch=512;cp.n_threads=8;cp.n_threads_batch=8;
 struct llama_context *ctx=p_llama_init_from_model(m,cp);if(!ctx)return 4;
 const int layers[]={0,8,16,24,32}; const int n_layers=5;
 if(p_llama_model_n_layer(m)<=layers[n_layers-1]){fprintf(stderr,"Not enough layers\n");return 4;}
 for(int j=0;j<n_layers;j++)p_llama_set_embeddings_layer_inp(ctx,layers[j],true);
 const struct llama_vocab *v=p_llama_model_get_vocab(m);int width=p_llama_model_n_embd(m);
 FILE *in=fopen(argv[2],"rb"),*out=fopen(argv[3],"wb");if(!in||!out)return 5;
 char line[8192];int row=0;while(fgets(line,sizeof(line),in)){
  size_t len=strcspn(line,"\r\n");line[len]=0;if(!len)continue;
  llama_token tokens[1024];int n=0;char *cursor=strtok(line," ");if(!cursor)return 6;int prefix=(int)strtol(cursor,NULL,10);cursor=strtok(NULL," ");while(cursor && n<1024){tokens[n++]=(llama_token)strtol(cursor,NULL,10);cursor=strtok(NULL," ");}if(cursor)return 6;
  if(n<=0||n>1024||prefix<=0||prefix>=n){fprintf(stderr,"tokenization failed row %d: %d prefix %d\n",row,n,prefix);return 6;}
  p_llama_memory_clear(p_llama_get_memory(ctx),true);
  struct llama_batch b=p_llama_batch_get_one(tokens,n);if(p_llama_decode(ctx,b))return 7;
  for(int j=0;j<n_layers;j++){float *x=p_llama_get_embeddings_layer_inp(ctx,layers[j]);if(!x)return 8;
   for(int position=0;position<3;position++)for(int i=0;i<width;i++){
    double sum=0;float value;
    if(position==0)value=x[(prefix-1)*width+i];
    else if(position==1)value=x[(n-1)*width+i];
    else{for(int t=prefix;t<n;t++)sum+=x[t*width+i];value=(float)(sum/(n-prefix));}
    if(!isfinite(value))return 9;
    if(fwrite(&value,sizeof(float),1,out)!=1)return 10;
   }
  }
  printf("row=%d tokens=%d width=%d\n",row,n,width);fflush(stdout);row++;
 }
 fclose(in);fclose(out);p_llama_free(ctx);p_llama_model_free(m);return 0;
}



