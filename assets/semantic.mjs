import {Tokenizer} from './encoder/tokenizers.min.mjs';
import * as ort from './encoder/ort.wasm.min.mjs';
const base = new URL('./encoder/', import.meta.url);
const url = name => new URL(name,base).href;
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = base.href;
async function json(name) {
  const resp=await fetch(url(name));
  if (!resp.ok) throw Error('Unable to load '+name);
  return resp.json();
}
async function createSession() {
  // Reassemble the three same-origin model files in order, without a CDN.
  const parts=await Promise.all([0,1,2].map(async i=>{
    const resp=await fetch(url('model.onnx.part0'+i));
    if(!resp.ok) throw Error('Missing encoder part '+i);
    return resp.arrayBuffer();
  }));
  const model=new Uint8Array(await new Blob(parts).arrayBuffer());
  return ort.InferenceSession.create(model,{executionProviders:['wasm']});
}
async function load() {
  const [spec,config,session]=await Promise.all([
    json('tokenizer.json'),json('tokenizer_config.json'),
    createSession()
  ]);
  return {tokenizer:new Tokenizer(spec,config),session};
}
let pending;
export async function embed(text) {
  if(!pending)pending=load().catch(err=>{pending=null;throw err});
  const {tokenizer,session}=await pending;
  const {ids}=tokenizer.encode(text);
  if(ids.length>256)ids.splice(255,ids.length-256);
  const tensor=values=>new ort.Tensor('int64',BigInt64Array.from(values,BigInt),[1,ids.length]);
  const result=await session.run({input_ids:tensor(ids),attention_mask:tensor(ids.map(()=>1)),
    token_type_ids:tensor(ids.map(()=>0))});
  const tokens=result.last_hidden_state.data;
  const vec=new Float64Array(384);
  for(let i=0;i<tokens.length;i++)vec[i%384]+=tokens[i];
  const norm=Math.hypot(...vec)||1;
  return vec.map(x=>x/norm);
}
