from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'tmp/pdfs/teamcraft_examples'
OUT = ROOT / 'proposal/teamcraft_five_examples.pdf'
pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
W, H = A4
M = 38
INK = colors.HexColor('#172c38')
TEAL = colors.HexColor('#176b7d')
MUTED = colors.HexColor('#5d6b72')
PALE = colors.HexColor('#edf5f6')

def sty(name, size, leading=None, color=INK, after=5):
    return ParagraphStyle(name, fontName='STSong-Light', fontSize=size,
                           leading=leading or size * 1.55, textColor=color,
                           spaceAfter=after, wordWrap='CJK')

TITLE = sty('title', 22, 30)
SUB = sty('sub', 11, 18, TEAL, 10)
H1 = sty('h1', 15, 23, TEAL, 8)
H2 = sty('h2', 10.2, 16, INK, 4)
BODY = sty('body', 9, 14, INK, 6)
SMALL = sty('small', 7.8, 12, MUTED, 4)

def P(text, style=BODY):
    return Paragraph(text, style)

class Doc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4, leftMargin=M, rightMargin=M,
                         topMargin=42, bottomMargin=38,
                         title='TeamCraft 五个视觉通信样本')
        frame = Frame(M, 38, W - 2*M, H - 80, leftPadding=0,
                      rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates(PageTemplate(id='page', frames=[frame], onPage=self.header))

    def header(self, canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor('#c7d7da'))
        canvas.line(M, H-30, W-M, H-30)
        canvas.setFont('STSong-Light', 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(M, H-24, 'TeamCraft | AdaLoop 视觉通信样本')
        canvas.line(M, 28, W-M, 28)
        canvas.drawRightString(W-M, 17, str(doc.page))
        canvas.restoreState()

def photo(path, width, height):
    image = Image(str(path), width=width, height=height)
    image.hAlign = 'CENTER'
    return image

examples = [
    ('s96_i0', '96 / 0', 'sandstone', 'oak_planks', 'sandstone', 'purple_wool',
     '模型裁图包含目标附近的视觉信息，但接收器选择了 oak_planks；Oracle 选择 sandstone。这个例子显示，区域中有物体不等于接收器能确定目标材料。'),
    ('s111_i4', '111 / 4', 'iron_ore', 'bricks', 'iron_ore', 'bricks',
     '模型回复被判断为 bricks，Oracle 回复被判断为 iron_ore。当前结果更像接收器的材料判别失败，不能只凭最终预测把责任归给 sender。'),
    ('s138_i3', '138 / 3', 'bookshelf', 'oak_log', 'bookshelf', 'bricks',
     '模型裁图与 Oracle 区域有重叠，也包含 oak_log 和 iron_ore。接收器选 oak_log，Oracle 选 bookshelf；这个物理案例支持“混合物体造成接收器歧义”的解释。'),
    ('s145_i5', '145 / 5', 'bookshelf', 'oak_fence', 'bookshelf', 'oak_fence',
     '模型看到了目标附近的结构，但接收器把它判断成 oak_fence。目标证据可能存在，只是没有从邻近木质物体中充分突出。'),
    ('s146_i5', '146 / 5', 'iron_ore', 'iron_ore', 'iron_ore', 'sandstone',
     '这是模型判断正确的样本：模型回复和 Oracle 都得到 iron_ore。它说明 AdaLoop 不是每次都失败，问题是正确率和目标依赖性还不稳定。'),
]

story = [Spacer(1, 22), P('TeamCraft 五个视觉通信样本', TITLE),
         P('Request、sender 原图、AdaLoop 裁图与 Oracle 裁图的逐例解释', SUB),
         P('测试集留出决策；模型为 Qwen2.5-VL-3B AdaLoop spatial depth-3；Oracle 为任务标注目标框。', SMALL),
         Spacer(1, 12), P('如何阅读', H1),
         P('Request 是接收者看到的现场视角；Sender 原图是发送者私有的目标结构视角；AdaLoop crop 是模型选出的 160×160 区域；Oracle crop 是按隐藏任务标注截出的目标区域。Oracle 只用于评测接收器上限，不在运行时提供给模型。', BODY),
         P('每一页同时观察两个问题：模型是否截到了目标附近的视觉证据？即使截到了，接收器能否从多个相邻物体中识别出应该放的材料？因此模型裁图和 Oracle 裁图不同，不等于模型一定截错。', BODY), PageBreak()]

for number, (key, label, target, model, oracle, shuffle, explanation) in enumerate(examples, 1):
    story += [P(f'样本 {number}：seed / index {label}  |  目标材料：{target}', H1),
              P(f'<b>结果：</b> Oracle → <font color="#237b5b">{oracle}</font>；AdaLoop → <font color="#c84c38">{model}</font>；请求打乱 → {shuffle}', H2)]
    row1 = [[photo(SRC / f'{key}_request.jpg', 80*mm, 55*mm),
             photo(SRC / f'{key}_sender.png', 80*mm, 55*mm)],
            [P('Request：接收者现场图', SMALL), P('Sender 原图：发送者私有目标图', SMALL)]]
    table1 = Table(row1, colWidths=[86*mm, 86*mm])
    table1.setStyle(TableStyle([('VALIGN', (0,0), (-1,-1), 'TOP'),
                                ('ALIGN', (0,0), (-1,-1), 'CENTER')]))
    row2 = [[photo(SRC / f'{key}_model.jpg', 62*mm, 62*mm),
             photo(SRC / f'{key}_oracle.jpg', 62*mm, 62*mm)],
            [P(f'AdaLoop crop：{model}', SMALL), P(f'Oracle crop：{oracle}', SMALL)]]
    table2 = Table(row2, colWidths=[86*mm, 86*mm])
    table2.setStyle(TableStyle([('VALIGN', (0,0), (-1,-1), 'TOP'),
                                ('ALIGN', (0,0), (-1,-1), 'CENTER')]))
    story += [table1, Spacer(1, 5), table2, Spacer(1, 8),
              P(explanation, BODY),
              P('解释边界：这些 predictions 使用固定视觉参考接收器，说明消息是否能被当前接收器利用，不等同于完整端到端策略性能。', SMALL)]
    if number < len(examples):
        story.append(PageBreak())

story += [PageBreak(), P('综合结论', TITLE),
          P('这五个样本说明，评价 AdaLoop 不能只看“裁图看起来是否包含物体”。应该分开报告：', H1),
          P('1. 目标覆盖：模型裁图是否覆盖 Oracle 目标区域；\n2. 目标显著性：目标区域是否被邻近物体淹没；\n3. 接收器识别：收到模型图后是否判断正确；\n4. 真实动作：材料选择是否转化为正确放置。', BODY),
          P('这些样本中既有模型判断正确，也有模型裁图包含目标证据但接收器判断错误的情况。因此更稳妥的结论是：AdaLoop 具备合理的视觉区域选择能力，但 request 对目标位置的指代和接收器对混合物体的判别仍然是瓶颈。', BODY),
          P('原始图片、模型 checkpoint 与完整记录仍保存在远端 Ceph；本 PDF 只包含用于解释的五个样本。', SMALL)]

Doc(OUT).build(story)
print(OUT)
