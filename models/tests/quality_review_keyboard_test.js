// Node-only UI state tests with a simulated DOM; does not operate a browser or review real data.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const path = require('node:path');

async function test() {
  const elements = new Map();
  const handlers = {};
  const element = () => ({value:'', disabled:false, append(){}, querySelectorAll(){return [];}});
  const document = {getElementById(id){if(!elements.has(id))elements.set(id, element());return elements.get(id);},
    createElement:element, createTextNode(x){return x;}, addEventListener(k,f){handlers[k]=f;}};
  document.getElementById('filter').value='pending';
  const context=vm.createContext({document,window:{addEventListener(){}},crypto:{randomUUID:()=>String(Math.random())},console});
  const html=fs.readFileSync(path.join(__dirname,'../../data/stroke_quality_review.html'),'utf8');
  const script=html.match(/<script>([\s\S]*?)<\/script>/)[1].replace(/start\(\);\s*$/,'');
  vm.runInContext(script,context);
  vm.runInContext(`
    var submissions=0, advances=0;
    current={subject:{id:1,revision:0},following_id:2}; loaded=true;
    api=async function(url,payload){if(payload){submissions++;return {saved:true};}
      return {counts:{pending:2,accepted:0,rejected:0,uncertain:0},total:2,meta:{review_scope:['path']},current:2};};
    load=async function(id){advances++;current={subject:{id,revision:0},following_id:id+1};loaded=true;};
  `,context);
  const event=(key,repeat=false)=>({key,repeat,target:{tagName:'BODY'},preventDefault(){}});
  handlers.keydown(event('1'));
  await new Promise(resolve=>setImmediate(resolve));
  handlers.keydown(event('1',true));
  handlers.keydown(event('1'));
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(vm.runInContext('submissions',context),1,'Held key must not review another stroke');
  handlers.keyup(event('1'));
  handlers.keydown(event('1'));
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(vm.runInContext('submissions',context),2);
  const before=vm.runInContext('advances',context);
  await vm.runInContext(`api=async function(){throw new Error('save failed');}; decide('rejected');`,context);
  assert.equal(vm.runInContext('advances',context),before,'Failed save must not advance');
  assert.ok(vm.runInContext('requestPending!==null',context),'Unacknowledged request must be retained for retry');
  vm.runInContext('loaded=false;requestPending=null;',context);
  await vm.runInContext(`decide('accepted')`,context);
  assert.equal(vm.runInContext('advances',context),before,'Unloaded image must block a decision');
  const old=vm.runInContext('submissions',context);
  handlers.keyup(event('2'));
  handlers.keydown({...event('2'),target:{tagName:'INPUT'}});
  assert.equal(vm.runInContext('submissions',context),old,'Input focus must block shortcuts');
  console.log('Keyboard repeat, failed save, unloaded image, and input-focus tests passed.');
}
module.exports = test;
if (require.main === module) test().catch(e=>{console.error(e);process.exitCode=1;});
