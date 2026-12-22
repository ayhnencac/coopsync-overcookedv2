"""Build the English course proposal from current controlled pilot findings."""
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER,TA_LEFT
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,KeepTogether
from reportlab.graphics.shapes import Drawing,Rect,String,Line,Polygon

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/pdf/partner_loop_proposal.pdf';OUT.parent.mkdir(parents=True,exist_ok=True)
navy=colors.HexColor('#18304a');teal=colors.HexColor('#146c78');pale=colors.HexColor('#eaf3f4');muted=colors.HexColor('#526272')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='TitleX',fontName='Helvetica-Bold',fontSize=15,leading=18,textColor=navy,spaceAfter=6))
styles.add(ParagraphStyle(name='SubX',fontName='Helvetica',fontSize=9,leading=12,textColor=muted,spaceAfter=10))
styles.add(ParagraphStyle(name='H1X',fontName='Helvetica-Bold',fontSize=10.5,leading=13,textColor=teal,spaceBefore=8,spaceAfter=2))
styles.add(ParagraphStyle(name='BodyX',fontName='Helvetica',fontSize=8.45,leading=10.9,spaceAfter=2.5))
styles.add(ParagraphStyle(name='SmallX',fontName='Helvetica',fontSize=8,leading=10.5,spaceAfter=3))
styles.add(ParagraphStyle(name='CaptionX',fontName='Helvetica-Oblique',fontSize=8,leading=10,textColor=muted,spaceAfter=5))

def P(t,style='BodyX'):return Paragraph(t,styles[style])
def H(t):return P(t,'H1X')
def diagram():
    d=Drawing(500,118)
    d.add(Rect(0,20,168,86,rx=6,ry=6,fillColor=colors.HexColor('#f0f6fa'),strokeColor=navy,strokeWidth=.8))
    d.add(String(12,91,'Agent A: private RGB scene',fontName='Helvetica-Bold',fontSize=9,fillColor=navy))
    tiles=[colors.HexColor(c) for c in ('#db7067','#69a879','#718ec7','#dcc670')]
    for i,c in enumerate(tiles):
        x=12+38*i;d.add(Rect(x,38,31,39,fillColor=c,strokeColor=navy,strokeWidth=.5))
        for j in range(4):d.add(Line(x+4,43+7*j,x+27,43+7*j,strokeColor=colors.white,strokeWidth=.5))
    d.add(Rect(328,20,172,86,rx=6,ry=6,fillColor=colors.HexColor('#f6f5ec'),strokeColor=navy,strokeWidth=.8))
    d.add(String(340,91,'Agent B: candidate RGB scenes',fontName='Helvetica-Bold',fontSize=9,fillColor=navy))
    for i in range(4):
        x=340+38*i;d.add(Rect(x,38,31,39,fillColor=colors.HexColor('#b5ccd2'),strokeColor=navy,strokeWidth=.5))
        d.add(String(x+10,51,str(i+1),fontName='Helvetica-Bold',fontSize=12,fillColor=navy))
    d.add(Line(330,83,171,83,strokeColor=teal,strokeWidth=1.4));d.add(Polygon([171,83,178,87,178,79],fillColor=teal,strokeColor=teal))
    d.add(String(197,91,'request: RGB glyph',fontName='Helvetica',fontSize=8,fillColor=teal))
    d.add(Line(170,47,328,47,strokeColor=teal,strokeWidth=1.4));d.add(Polygon([328,47,321,51,321,43],fillColor=teal,strokeColor=teal))
    d.add(String(207,34,'reply: one RGB tile',fontName='Helvetica',fontSize=8,fillColor=teal))
    return d

story=[]
story += [P('Partner-Conditioned Visual Reprocessing for Multimodal Multi-Agent Communication','TitleX'),P('Interactive AI 2026 Fall | Course project proposal | Team members / emails: __________________________','SubX')]
story += [H('1. Research question'),P('In TeamCraft, can one Minecraft agent improve a teammate\'s next action by sending a bounded RGB crop, and can a request-conditioned visual loop choose what to inspect at a fixed byte budget? We compare image crops, short text, and symbolic messages on paired builds. The synthetic pointer task diagnoses the visual loop. TDW-Game/Cook provide a secondary embodied control. TeamCraft policy evaluation remains to be run.')]
story += [H('2. Relation to AdaLoop'),P('<link href="https://arxiv.org/abs/2610.21323" color="#146c78">AdaLoop: Thinking with the Vision Encoder</link> loops question-conditioned transformations inside a frozen pretrained VLM vision encoder. It supervises final answers at each depth without visual-location labels. Our partner supplies an RGB glyph plus text, and the outcome is its downstream decision after an RGB reply. Our small scratch-trained visual loop uses simulator-provided glyph and pointer locations during training, a different supervision regime. We also test instruction-dependent early stopping.')]
story += [P('<link href="https://aclanthology.org/P19-1651/" color="#146c78">CoDraw</link> and <link href="https://aclanthology.org/2021.emnlp-main.141/" color="#146c78">Iconary</link> study grounded communication with drawing and text. <link href="https://arxiv.org/abs/2410.07553" color="#146c78">COMMA</link> studies asymmetric multimodal agents communicating through language. Our question is where partner feedback enters the sender\'s visual computation when its reply is a bounded RGB crop.')]
story += [P('Communication protocol: the main game sends an RGB glyph request and receives an RGB crop; the pointer-chain variant also sends direction and hop-count words. TDW pilots transmit one-bit yes/no decisions from a frozen VLM; these are equivalent to a fixed two-word vocabulary. The completed RGB transmission and trained visual loop are synthetic. Embodied RGB crop exchange has no completed closed-loop result yet. The planned natural-scene comparison holds the encoded-byte budget fixed across short text, symbolic labels and RGB crops, then compares one, fixed repeated and request-conditioned visual passes within the RGB condition.','SmallX')]
story += [P('Environment selection: TeamCraft supplies multiple active agents, RGB views, multimodal goals and building tasks. Its central API exposes all agent views, so our adapter assigns private target views and hides target voxels from each policy. We added a bounded RGB image channel. Two official build scenes passed reset and image transfer; a separate answer-key probe placed two blocks in the shared world. A building-policy comparison remains open. COMBO TDW-Game/Cook supply a second active environment. PARTNR household and COMRAD first-person cooperation are feasibility candidates. The TDW pilots exchange only one-bit votes and have not shown a reliable visual-loop gain. All TeamCraft runtime assets and outputs reside on verified Ceph storage.','SmallX')]
story += [H('3. Coordinate-free RGB interaction'),diagram(),P('A sees four private 16x16 RGB tiles, each with sixteen glyph patches. B sees four independently rendered candidate scenes and sends a small RGB glyph image, with no coordinate or text. A searches the tiles and replies with one full RGB tile; B does not receive its index. B locates the glyph from its own images and reads an adjacent visual attribute in the returned pixels. The first reply determines which of two visual glyphs B asks about next.','CaptionX')]
story += [P('Scenes are procedurally generated. All four candidate latent scenes are constructed before the target is selected uniformly. Every candidate places each request glyph in the same tile and position, so the sender\'s tile choice cannot identify the target. Candidate identity is encoded only in the adjacent attribute pixels. Candidate views have independent exposure and noise. The stateful API exposes separate observations, actions, and terminal joint reward.')]
story += [P('A harder payload-essential variant uses eight candidates and three adaptive RGB requests. Its seven glyph options form a binary tree. Across three training x three test seeds, early visual matching reached 99.60% / 99.10% at noise 0.05/0.08, versus 50.20% / 48.89% for matched pooled late matching. Blanking reply attributes gave 13.51% (12.5% chance). Companion symbolic variants stress feedback placement and localization.')]
story += [P('A text-plus-RGB two-hop extension adds a LEFT/RIGHT word to the glyph request. A locates the glyph, follows the neighboring visual pointer in the named direction, and sends the pointed-to tile. The corrected generator puts valid pointers on both sides. A learned structured sender reached 99.86% / 99.72% at noise 0.05/0.08; a matched no-word model reached 55.23% / 54.96%. Reversing the word gave 25.90% / 25.93% and blanking the RGB reply gave 25.23% / 25.26%. The matched recurrent model reached 99.61% / 99.63% / 99.62% at depths 1/2/3 under noise 0.08. Staged glyph-then-pointer attention was accurate but did not improve final accuracy. Earlier two-hop runs had a visual direction shortcut and are diagnostics.')]
story += [P('The synthetic pointer-chain diagnostic makes the second pointer visible only after the first lookup. An 88,836-parameter shared-query loop scored 63.81% with final-answer loss and 99.22% with supervised intermediate visual locations at three passes. Across eight training seeds the paired gain was +36.95 points. A specified one/two-hop stop rule averaged 2.505 passes at 99.10% accuracy. These simulator location labels make the supervision stronger than AdaLoop training.')]
story += [PageBreak(),H('4. Models and learning'),P('In TeamCraft, each agent keeps spatial tokens from its own RGB camera and assigned target views. A teammate sends an RGB view of its unfinished build. The sender scores private regions against that request and sends a JPEG crop; a small learned stop head may request another visual pass. We plan to freeze the base vision-language policy and train only the crop selector and stop head using the reduction in the receiver\'s next-action loss when a crop is revealed. Target voxels supply training labels and scoring, never policy observations.'),P('The completed synthetic matched pair has 18,753 trainable parameters and the same patch and clue encoders. Early visual matching compares the RGB clue with each spatial patch before aggregating evidence. Late matching averages patch embeddings first, then compares the clue. Both are trained from scratch with supervised target-tile labels on generated episodes and evaluated on held-out scene seeds. This isolates whether the sender preserves spatial evidence until the partner request arrives.')]
story += [P('The primary early model has a query-independent patch encoder: its advantage tests query timing relative to pooling. A matched RGB-task control reuses a weight-tied visual body for three passes, places the clue inside each pass versus at a spatial-token readout, supervises every depth, and tests answer-stability stopping. At noise 0.08, depth-1 late/early accuracies were 99.26% / 99.41%; repeating the body did not improve either variant. B is a fixed image-derived matcher to isolate sender learning.')]
story += [P('For the pointer chain, an 88,836-parameter query attends to 64 RGB spatial tokens and updates through a shared GRU at each pass. It has no explicit cross-tile pointer lookup. Simulator labels supervise attention to the glyph, first pointer, and second pointer during training only. A larger full-token Transformer with final-answer training remained near 64% after 20,000 updates. Replacing 90% of visual-location labels with same-batch targets retained 98.62% accuracy, while 95% replacement fell to 64.88%; the process signal can be noisy but cannot vanish. B remains fixed.')]
story += [H('5. Evaluation'),P('For TeamCraft, compare paired scenes under no message, short text, symbolic label, fixed JPEG view, one-pass learned crop, and adaptive crop at matched encoded-byte budgets. Report completed builds, correct-block fraction, action steps, bytes, and visual passes. The synthetic diagnostic reports four-candidate accuracy after two turns, sender tile accuracy, shuffled-request and fixed-request controls, fresh seeds, and scene-level uncertainty.')]
story += [H('6. Developmental evidence')]
rows=[['Payload-essential task','Blank reply','Late match','Early match'],['Noise 0.05 / 4 candidates','25.4%','63.3%','99.7%'],['Noise 0.08 / 4 candidates','25.4%','61.9%','99.4%']]
t=Table(rows,colWidths=[142,93,93,93],hAlign='LEFT')
t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),navy),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTNAME',(0,1),(-1,-1),'Helvetica'),('FONTSIZE',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),4),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,pale]),('LINEBELOW',(0,-1),(-1,-1),.5,muted)]))
story += [t,Spacer(1,5),P('Three sender training seeds x three held-out test seeds, 4,000 updates. Both learned senders have 18,753 parameters. B receives RGB reply pixels without a tile index.','CaptionX')]
story += [P('An earlier candidate generator had a target shortcut: the correct candidate retained more requested active marks than distractors. We exclude those results from the main evidence. In the corrected task, a candidate-only control is at 25% chance by construction and measured 24.2%. The oracle sender reaches 100.0% and 99.2% at noise 0.1 and 0.2.')]
story += [P('At noise 0.08 the paired early-minus-late difference was +37.52 percentage points across three training seeds (exploratory 95% t interval +35.54 to +39.51). The oracle sender reached 99.90%; blanking return pixels gave 25.39%. On three additional fresh seeds, adaptive early accuracy was 99.39%, versus 75.25% / 73.27% for fixed second requests and 39.95% when the RGB clue to A was shuffled. Held-out glyph requests retained 99.48% at noise 0.08. The prior sender-search diagnostic passed A\'s tile index to B and is excluded from this primary evidence.')]
story += [P('In the corrected symbolic 64-mark companion task, compact pooled late matching scored 66.6% versus 97.4% for early feedback at standard noise. A stronger late model retaining spatial tokens reached 94.4% versus 95.4% early after longer training; the difference is uncertain. The RGB recurrence pair also nearly ties. Thus the established effect concerns preserving spatial evidence before pooling, not a universal advantage over all late fusion or repeated vision.')]
story += [P('The eight-candidate, three-turn extension gave 96.6% transfer accuracy for compact early feedback versus 56.9% for the pooled head. Exact-distribution training reached 95.01% versus 56.78% at noise 0.1; fixing later requests reduced the early model to 50.43%. A stronger spatial-token late model reached 84.53%, and its gap to the 93.39% early counterpart varied substantially across training seeds. A coordinate-assisted RGB-glyph control reaches 99.0% at moderate noise and generalizes across held-out glyph identities; it uses an explicit coordinate lookup, unlike the primary task.')]
story += [H('7. Feasibility, limits, deliverables'),P('Runs use one allocated H100 at a time. Scripts verify the Ceph mount, capacity, writable path and GPU occupancy, and monitor Ceph and node disk. The RGB tasks use synthetic glyphs and structured text; B is fixed. Visual intermediate labels come from the simulator. Integer-parity glyph holdout (97.47% to 89.63%) also flips one patch bit; balanced disjoint identities retained 99.25%/99.28%. Benchmark pilots use frozen VLMs on natural images. Transfer of the trained pointer model to these tasks remains open.')]
story += [P('Deliverables: reproducible generator and stateful interaction API; training and control scripts; held-out seed lists; remote checkpoints and raw results; ablation tables; failure analysis; and a short two-turn RGB demo. Team names and roles will be added after group formation.')]
story += [P('References: Han et al., <i>AdaLoop</i>, arXiv:2610.21323 (2026); Kim et al., <i>CoDraw</i>, ACL (2019); Clark et al., <i>Iconary</i>, EMNLP (2021); Ossowski et al., <i>COMMA</i>, TMLR (2025). Links appear above.','SmallX')]

# Keep the benchmark evidence synchronized with the editable proposal.
draft = (ROOT/'proposal/partner_loop_draft.md').read_text()
table_text = draft[draft.index('| Benchmark and pilot scope'):].split('\n\n',1)[0]
cells = [line.strip('|').split('|') for line in table_text.splitlines()]
benchmark_rows = [[P(cell.strip(), 'SmallX') for cell in row] for row in [cells[0], *cells[2:]]]
benchmark_table = Table(benchmark_rows,colWidths=[115,135,110,144],repeatRows=1,hAlign='LEFT')
benchmark_table.setStyle(TableStyle([
    ('VALIGN',(0,0),(-1,-1),'TOP'), ('BACKGROUND',(0,0),(-1,0),pale),
    ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f5f8fa')]),
    ('LINEBELOW',(0,0),(-1,0),1,teal), ('TOPPADDING',(0,0),(-1,-1),6),
    ('BOTTOMPADDING',(0,0),(-1,-1),5)]))
story += [PageBreak(),P('Communication efficiency across benchmarks','TitleX'),
          P('The pilots compare outcomes within each task. Communication costs include both directions where applicable. Offline replay, modified tasks and simulator runs are identified in the table.'),
          benchmark_table]
def footer(canvas,doc):
    canvas.setStrokeColor(colors.HexColor('#d5dfe4'));canvas.line(43,36,552,36)
    canvas.setFont('Helvetica',8);canvas.setFillColor(muted)
    canvas.drawString(43,24,'Interactive AI 2026 Fall | Working proposal')
    canvas.drawRightString(552,24,str(doc.page))

doc=SimpleDocTemplate(str(OUT),pagesize=(595.28,841.89),leftMargin=43,rightMargin=43,topMargin=42,bottomMargin=48,title='Partner-Conditioned Visual Reprocessing',author='Interactive AI project team')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
