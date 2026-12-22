"""Reproduce CPU diagnostics and preview; no model calls, training or GPU use."""
import json
from pathlib import Path
from PIL import Image, ImageDraw
from pilot import truth, write_json
from channels import as_json, as_prose, parse_prose, validate_scene
from harness import select_tasks


def main():
    root=Path('outputs/pilot');out=Path('reports');out.mkdir(exist_ok=True)
    rows=[]
    for task in select_tasks(root,24):
        folder=root/task['task_id']
        scene=json.loads((folder/'private.json').read_text())['scene']
        questions=json.loads((folder/'receiver.json').read_text())['questions']
        damaged=json.loads(json.dumps(scene));damaged['edges']=damaged['edges'][1:]
        impacted=[q for q in questions if truth(scene,q)!=truth(damaged,q)]
        rows.append({'task':task['task_id'],'nodes':task['nodes'],'edges':len(scene['edges']),
                     'removed_edge':scene['edges'][0],'questions_changed':len(impacted),
                     'json_bytes':len(as_json(scene).encode()),'prose_bytes':len(as_prose(scene).encode()),
                     'png_bytes':(folder/'sender.png').stat().st_size,
                     'roundtrip_ok':parse_prose(as_prose(scene))==validate_scene(scene)})
    result={'experiment_type':'CPU structural diagnostics, not model inference','tasks':len(rows),
            'all_roundtrips_exact':all(r['roundtrip_ok'] for r in rows),
            'questions_changed_by_one_edge_removal':sum(r['questions_changed'] for r in rows),
            'questions_total':288,'rows':rows}
    write_json(out/'cpu_diagnostics.json',result)
    canvas=Image.new('RGB',(960,680),'#eeeeee');draw=ImageDraw.Draw(canvas)
    for i,t in enumerate(select_tasks(root,6)):
        with Image.open(root/t['task_id']/'sender.png') as im:
            x=(i%3)*320+10;y=(i//3)*340+25
            canvas.paste(im.resize((300,300)),(x,y))
            draw.text((x,y-18),t['task_id'],fill='black')
    canvas.save(out/'pilot_contact_sheet.png')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


if __name__=='__main__':main()
