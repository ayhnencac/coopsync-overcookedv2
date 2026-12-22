import copy,json,random,tempfile,unittest
from pathlib import Path
from selector.data import facts_from_scene,features,coverage,gains,choose,symbolic_answers,make_splits
from selector.protocol import request_packet

class SelectorTests(unittest.TestCase):
    def setUp(self):
        self.scene={'nodes':{'A':[0,0],'B':[1,0],'C':[1,1]},'edges':[['A','B']]}
        self.facts=facts_from_scene(self.scene)
        self.qs=[{'id':'q0','a':'A','b':'B','relation':'left_of'},{'id':'q1','a':'B','b':'C','relation':'connected'}]
    def test_absent_edge_requires_explicit_complete_list(self):
        self.assertEqual(symbolic_answers([],self.qs),{})
        f=next(f for f in self.facts if f['kind']=='neighbors' and f['node']=='C')
        self.assertEqual(symbolic_answers([f],self.qs),{'q1':False})
        self.assertEqual(symbolic_answers(self.facts,self.qs),{'q0':True,'q1':False})
    def test_partial_positions_do_not_count_as_answerable(self):
        fs=[f for f in self.facts if f['kind']=='position' and f['node']=='A']
        self.assertEqual(coverage(fs,self.qs[0]),.5)
        self.assertNotIn('q0',symbolic_answers(fs,self.qs))
    def test_features_do_not_contain_payload_or_answers(self):
        q=self.qs[0];f=self.facts[0];changed=copy.deepcopy(f);changed['xy']=[3,3]
        self.assertEqual(features(f,q,[]),features(changed,q,[]))
        self.assertEqual(len(features(f,q,[])),9)
        neighbor=self.facts[1];other=copy.deepcopy(neighbor);other['neighbors']=['C']
        self.assertEqual(features(neighbor,q,[]),features(other,q,[]))
    def test_gains_and_budget_and_canonical_order(self):
        for policy in ('random','fixed','frequency','greedy_coverage','learned'):
            chosen=choose(self.facts,self.qs,2,policy,random.Random(1),lambda x:[0]*len(x))
            self.assertEqual(len(chosen),2);self.assertEqual(len({(f['kind'],f['node']) for f in chosen}),2)
            self.assertEqual(chosen,sorted(chosen,key=lambda f:(f['kind'],f['node'])))
        chosen=choose(self.facts,self.qs,3,'greedy_coverage')
        self.assertEqual(len(symbolic_answers(chosen,self.qs)),2)
        self.assertEqual(gains(chosen[0],self.qs,chosen),[0,0])
    def test_split_isolation_and_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_splits(tmp,(5,3,3,2),81);seen=set()
            for split in ('train','validation','test','calibration'):
                rows=json.loads((Path(tmp)/(split+'.json')).read_text())
                for r in rows:
                    self.assertNotIn(r['scene_hash'],seen);seen.add(r['scene_hash'])
                    self.assertEqual(symbolic_answers(r['facts'],r['request']),r['answers'])
    def test_receiver_packet_never_reads_answers(self):
        task={'id':'x','request':self.qs,'answers':{'q0':True},'scene':self.scene}
        with tempfile.TemporaryDirectory() as tmp:
            a=request_packet(task,self.facts,'json',Path(tmp),'a')
            task['answers']={'q0':False};task['scene']={}
            b=request_packet(task,self.facts,'json',Path(tmp),'b')
            self.assertEqual(a,b)

if __name__=='__main__':unittest.main()
