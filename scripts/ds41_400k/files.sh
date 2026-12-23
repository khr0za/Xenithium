# The model files that the run reads. Shard 7 of the GGUF is left out: it holds only the Engram table, and the run uses the MXFP8 file for that.
M=$(cd "$(dirname "$0")/../../models" && pwd)/DeepSeek-V4.1-Flash-1214
echo $M-GGUF-UD-IQ3_XXS/*-0000[1-6]-of-00007.gguf $M-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf $M-engram/*.gguf_file
