"""Build the Chinese course-project experiment record PDF with ReportLab."""
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, KeepTogether, PageBreak, PageTemplate,
    Paragraph, Spacer, Table, TableStyle,
)


OUT = Path(__file__).with_name('experiment_record.pdf')
pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
INK = colors.HexColor('#172432')
ACCENT = colors.HexColor('#17667A')
PALE = colors.HexColor('#EDF5F6')
GRAY = colors.HexColor('#5E6A72')
RULE = colors.HexColor('#CBD8DB')
WHITE = colors.white
PAGE_W, PAGE_H = A4
MARGIN = 42
WIDTH = PAGE_W - 2 * MARGIN


def style(name, size=9.4, leading=15.1, color=INK, space_after=7,
          align=TA_LEFT):
    return ParagraphStyle(name, fontName='STSong-Light', fontSize=size,
                          leading=leading, textColor=color,
                          spaceAfter=space_after, alignment=align,
                          wordWrap='CJK')


TITLE = style('title', 23, 32, INK, 16)
SUBTITLE = style('subtitle', 12, 19, ACCENT, 12)
H1 = style('h1', 15, 24, ACCENT, 10)
H2 = style('h2', 11, 18, INK, 7)
BODY = style('body')
SMALL = style('small', 8.2, 13.3, GRAY, 5)
CELL = style('cell', 8.1, 12.6, INK, 0)
HEAD = style('head', 8.1, 12.6, WHITE, 0)
KPI = style('kpi', 12, 18, ACCENT, 0, TA_CENTER)
KPI_LABEL = style('kpi-label', 8, 12, GRAY, 0, TA_CENTER)


def P(text, st=BODY):
    return Paragraph(text, st)


def section(title):
    return [Spacer(1, 7), P(title, H1)]


def note(text):
    return P('说明：' + text, SMALL)


def data_table(headers, rows, widths, *, font=8.1, repeat=1):
    if font != 8.1:
        cell_style = style('cell-' + str(font), font, font * 1.55, INK, 0)
        head_style = style('head-' + str(font), font, font * 1.55, WHITE, 0)
    else:
        cell_style, head_style = CELL, HEAD
    data = [[P(escape(str(x)), head_style) for x in headers]]
    data += [[P(escape(str(x)), cell_style) for x in row] for row in rows]
    t = Table(data, colWidths=widths, repeatRows=repeat, hAlign='LEFT')
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), ACCENT),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [WHITE, PALE]),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 7),
        ('RIGHTPADDING', (0, 0), (-1, -1), 7),
        ('TOPPADDING', (0, 0), (-1, -1), 7),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
        ('LINEBELOW', (0, -1), (-1, -1), .5, RULE),
    ]))
    return t


class Report(BaseDocTemplate):
    def __init__(self, filename):
        super().__init__(str(filename), pagesize=A4,
                         leftMargin=MARGIN, rightMargin=MARGIN,
                         topMargin=48, bottomMargin=44,
                         title='AdaLoop 多智能体多模态交流实验记录',
                         author='Interactive AI course project')
        frame = Frame(MARGIN, 44, WIDTH, PAGE_H - 92,
                      leftPadding=0, rightPadding=0,
                      topPadding=0, bottomPadding=0)
        self.addPageTemplates(PageTemplate(id='report', frames=[frame],
                                           onPage=self.decorate))

    def decorate(self, canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(RULE)
        canvas.line(MARGIN, PAGE_H - 35, PAGE_W - MARGIN, PAGE_H - 35)
        canvas.setFont('STSong-Light', 8)
        canvas.setFillColor(GRAY)
        canvas.drawString(MARGIN, PAGE_H - 29, 'Interactive AI 2026  |  实验记录')
        canvas.line(MARGIN, 35, PAGE_W - MARGIN, 35)
        canvas.drawString(MARGIN, 23, '证据截至 2026-12-05')
        canvas.drawRightString(PAGE_W - MARGIN, 23, f'{doc.page}')
        canvas.restoreState()


story = []

# Page 1 - scope and headline result.
story += [Spacer(1, 31), P('AdaLoop 多智能体多模态交流', TITLE),
          P('课程项目实验记录  |  TeamCraft + COMBO Cook / Game', SUBTITLE),
          P('组员：____________________    记录日期：2026 年 12 月 5 日', SMALL),
          Spacer(1, 13)]
story += section('研究问题与当前结论')
story += [P('问题：一个 agent 能否根据队友当前的 RGB 请求，反复检查自己的私有视觉观察，选择少量 JPEG 像素发送给队友，从而改善队友的下一步动作与团队任务进度？我们将 AdaLoop 的循环视觉编码思想用于“视觉请求 - 重看私有图像 - RGB 回复 - 接收者行动”的交互链。'),
          P('当前结论：<b>正确的私有 RGB 回复确实能改变 TeamCraft 接收者的放置结果；但训练后的 AdaLoop 选图器没有稳定优于固定裁图。</b> COMBO Cook / Game 的真实闭环迁移测试也未显示任务收益。Cook 的单场景模型裁图节省 5.2% 消息字节，但动作和进度不变，不能视作普遍的交流效率提升。')]
story += [Spacer(1, 8)]
metrics = Table([
    [P('17', KPI), P('3/3', KPI), P('0', KPI)],
    [P('TeamCraft 留出决策', KPI_LABEL), P('正确 RGB 的真实放置', KPI_LABEL), P('已证实的 AdaLoop 任务增益', KPI_LABEL)],
], colWidths=[WIDTH / 3] * 3)
metrics.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, -1), PALE),
    ('TOPPADDING', (0, 0), (-1, 0), 9),
    ('BOTTOMPADDING', (0, -1), (-1, -1), 10),
    ('LINEBEFORE', (1, 0), (1, -1), .6, RULE),
    ('LINEBEFORE', (2, 0), (2, -1), .6, RULE),
]))
story += [metrics, Spacer(1, 14)]
story += section('本记录包含什么')
story += [P('1. 三个真实交互环境的观察分配、消息通道与因果对照。'),
          P('2. Qwen2.5-VL-3B AdaLoop 发送者的训练设置、留出测试与消融。'),
          P('3. Minecraft 真实放置、COMBO 真实模拟器闭环运行，以及字节和动作比较。'),
          P('4. 负结果的解释、证据边界、复现文件位置和下一步研究条件。'),
          note('本报告中的 COMBO AdaLoop 是 TeamCraft 训练权重的冻结迁移；COMBO 接收者是冻结 VLM 判断器，物理动作仍由原环境规划器执行。')]
story.append(PageBreak())

# Page 2 - protocol and evidence standards.
story += section('1. 环境、观察与交流协议')
story += [P('我们在三个环境中统一检查“当前视觉请求 -> 发送者图像处理 -> 有界 JPEG 回复 -> 接收者判断 -> 环境动作”。评价指标包括正确动作、团队进度、发送字节数、视觉读取次数和不同请求下的行为变化。')]
story += [data_table(
    ['环境', '私有视觉与交互', '任务结果', '重要限制'],
    [
        ['TeamCraft Build（受控观察变体）', '接收者只有现场 RGB 与材料背包；发送者有目标结构 RGB。接收者指向待放方块，发送者回复裁图；接收者放置后世界改变。', '正确材料、正确放置、建造进度、双向 JPEG 字节。', '目标视图只给发送者是我们定义的受控变体，须与原 benchmark 观察分配分开报告。'],
        ['COMBO TDW-Cook', '两位厨师拥有各自 128x128 RGB；发送者给队友一张 64x64 JPEG 裁图。队友可决定是否请求帮忙。', '配方有序前缀、食材交接、动作与字节。', '原始规划器可读取双方物体和配方的结构化状态。'],
        ['COMBO TDW-Game', '两名玩家看到拼图桌面 RGB；当一方规划器等待时，可读队友 JPEG 并决定是否尝试另一传递方向。', '拼图块数、动作、奖励、字节与视觉读取。', '原始规划器可读取拼图映射和可达区域的结构化状态。'],
    ], [101, 195, 94, 121], font=7.8), Spacer(1, 12)]
story += section('2. 什么结果算作“视觉交流有效”')
story += [P('TeamCraft 的强对照是：在同一待放位置，正确 RGB、错误 RGB 和静默三种消息使接收者选出不同材料，并在真实 Minecraft 中得到不同放置结果。模型收益还需超过固定中心裁图和请求打乱。'),
          P('COMBO 的动作变化必须与队友特定图像内容有关；如果把队友图换成自己的图仍得到同一动作，就不能称为多智能体视觉交流收益。当前规划器具有全局状态访问，因此即使闭环运行改变了奖励，也不能直接证明 RGB 提供了原本不可见的信息。'),
          note('每一项结论均区分：离线分类 / 真实闭环动作、单场景 / 跨场景、非训练接收器 / 训练发送者。')]
story.append(PageBreak())

# Page 3 - preparation and architecture.
story += section('3. 数据准备与训练系统')
story += [P('TeamCraft 的受控变体按场景先划分再训练：9 个训练场景、36 个决策；1 个验证场景、2 个决策；5 个冻结测试场景、17 个决策。发送者用目标结构的 RGB，接收者不接收目标快照。测试决策从未进入训练图像参考库或接收者边际标签。'),
          data_table(['组件', '实际实现', '训练状态'], [
              ['视觉主干', 'Qwen2.5-VL-3B；反复调用已发布 AdaLoop Variant A 的视觉层段。', '基座冻结。'],
              ['请求条件器', '对接收者 RGB 请求提取视觉 token，投影到 AdaLN 条件向量。', '更新参数。'],
              ['裁图读出', '池化头或保留二维位置的空间交叉注意力头，从原始 RGB 选 JPEG 裁图。', '更新参数；比较 1 与 3 次视觉循环。'],
              ['TeamCraft 接收器', '训练场景 RGB 参考 + 环境原有纹理图的固定匹配器；按背包候选材料判断。', '非训练模块，用于诊断发送者是否给出可行动的图像。'],
          ], [105, 296, 110]), Spacer(1, 12)]
story += section('4. 训练目标的迭代')
story += [P('第一阶段用“裁图是否覆盖目标方块”监督；这能训练定位，却不保证接收者看图后采取正确动作。后续提出动作感知架构：为每个训练决策评估 391 个候选裁图，用留一训练场景的材料参考库计算“正确材料分数减最强错误材料分数”，训练发送者优先输出能改善接收者动作的图。'),
          P('在 32 个训练决策（8 个场景）的预处理里，26/32 至少有一个正边际裁图；标注中心自身只有 16/32 能被固定接收器正确识别。三个新模型分别为池化三循环、空间三循环、空间三循环加成对边际损失；均训练 60 次更新，并保持冻结测试集不变。'),
          note('这是实际训练的 ML 模块，不是手工选框；材料参考接收器本身仍是固定规则。')]
story.append(PageBreak())

# Page 4 - TeamCraft results.
story += section('5. TeamCraft：离线决策与真实放置')
story += [P('先验证接收者是否真的能利用图像。使用训练场景参考和环境原生纹理的固定混合库，在 17 个留出决策中，oracle 裁图使它选对 12/17；同场景错误 RGB 和静默均为 0/17。只用训练场景 RGB 时，对训练中出现的材料可达 8/11，而 6 个未见材料无法识别。')]
story += [data_table(['发送者最后裁图', '正确请求', '同场景请求打乱', '解释'], [
    ['固定中心', '5/17', '5/17', '非学习基线'],
    ['早期池化三循环', '5/17', '5/17', '未显示请求依赖'],
    ['动作边际池化三循环', '4/17', '5/17', '未优于中心'],
    ['动作边际空间三循环', '5/17', '3/17', '预测随请求变化较多，但正确数仍等于中心'],
    ['动作边际空间三循环 + 成对损失', '3/17', '4/17', '额外损失未改善结果'],
    ['Oracle 目标 RGB', '12/17', '-', '固定接收器的可用视觉上限'],
], [188, 76, 98, 149]), Spacer(1, 12)]
story += [P('真实 Minecraft 放置：在三个留出场景里，正确 RGB 导致 3/3 次正确材料放置；错误 RGB 与静默均为 0/3。前两个场景使用仅训练数据的参考库，第三个未见材料场景使用混合库。放置坐标来自任务标注，接收器决定材料；每组三次重置接近但非像素完全一致。'),
          P('模型选图的真实检验：在未见材料 bookshelf 场景，动作边际空间模型选出的 JPEG 让接收器选择 oak_log，放置命中 0；oracle JPEG 让它选择 bookshelf，命中 1。该一例确认了离线发现的模型失败，不能代表多场景团队回报。'),
          note('17 个测试决策只来自 5 个场景，打乱请求的 5/17 对 3/17 不是稳健统计收益；不应把裁图位置变化等同于协作改善。')]
story.append(PageBreak())

# Page 5 - COMBO.
story += section('6. COMBO：离线迁移与真实闭环')
story += [P('冻结 TeamCraft 训练的 AdaLoop 发送者，迁移到 COMBO 已保存的当前 RGB。离线 Game 20 行上，池化三循环、空间三循环和空间单循环的规划器动作类型一致数分别为 6/20、4/20、7/20；只看自己 RGB 为 9/20，打乱请求没有降低各模型的分数。Cook 6 行上所有方法均为 1/6。规划器标签由全局结构化状态生成，故这是跨环境行为模仿诊断，不是 RGB-only 准确率。')]
story += [data_table(['真实闭环场景', '模型裁图', '固定中心', '任务与动作'], [
    ['Game：种子 5554831，5 步', '2,718 字节；两次视觉读取；选框确实偏离中心。', '2,675 字节；两次视觉读取。', '双方每步 RGB 像素完全相同，所有联合动作完全相同；均 6/8 块，奖励 -47。'],
    ['Cook：种子 2602065，3 步', '7,425 字节；六次视觉读取。', '7,831 字节；六次视觉读取。', '联合动作完全相同；均 [0,0]/[4,4]，奖励 -108。决策 RGB 近似一致；在 0-255 范围内，每通道平均差约 0.46-0.48。'],
], [116, 121, 115, 159]), Spacer(1, 11)]
story += [P('Game 中模型比中心多发送 43 字节且无任务变化。Cook 中模型少发送 406 字节（5.2%），但无动作或进度收益。这两项均为单场景短程测试。此前同种子 Game 中，全队友 RGB 与重复自身 RGB 也给出相同动作，静默最终同样为 6/8；Cook 中全队友 RGB 与重复自身 RGB 也给出相同动作和 [0,0]/[4,4]。'),
          P('因此，“消息到达并改变判断器输出”和“队友特定像素促成更好的协作”必须分开。当前 COMBO 结果验证了消息通道、模型实时裁图和短程动作执行，但没有证明 AdaLoop 改善了团队交流效率。'),
          note('Cook 两次重置并非像素级完全相同，比较字节数时需保留这一条件；Game 的模型/中心决策帧则逐像素相同。')]
story.append(PageBreak())

# Page 6 - log and reproducibility.
story += section('7. 实验时间线与证据定位')
story += [data_table(['阶段', '已完成工作', '直接证据'], [
    ['环境与通道', 'TeamCraft 目标视图/现场视图交换；COMBO Cook、Game 官方 TDW 渲染与短程动作。', '真实 RGB、JPEG 字节、动作和奖励日志。'],
    ['数据与接收者门槛', 'TeamCraft 场景级拆分；正确/错误/静默 RGB；原生纹理开类参考；三个真实放置三元组。', '17 决策离线评分；3/3 对 0/3 的真实放置。'],
    ['模型训练', 'Qwen2.5-VL-3B 冻结主干；池化、空间与动作边际变体；60 更新、请求打乱。', 'Ceph 上的 .pt 检查点与逐行评估 JSON。'],
    ['跨环境迁移', '冻结 TeamCraft 发送者在 COMBO Cook/Game RGB 上离线选图，再进入真实短程闭环。', 'Game 与 Cook 模型/中心逐步比较 JSON。'],
], [92, 259, 160]), Spacer(1, 14)]
story += section('8. 复现位置与资源约束')
story += [P('本地文件：proposal/course_project_proposal.pdf 是课程 proposal；proposal/adaloop_embodied_proposal.md 保留完整实验沿革；remote/ 中保存训练、选图、COMBO 闭环与比较脚本。'),
          P('远端主目录：/home/hjh/interactive-ai-comm/benchmark_sources。TeamCraft 检查点和留出结果位于 adaloop/；真实放置对照位于 teamcraft/runtime/；COMBO 闭环比较位于 combo/runtime/logged_rgb/。关键摘要文件为 adaloop-game-live-43529-vs-center-43532.json 与 adaloop-cook-live-43535-vs-center-43537.json。大体积帧、模型和日志均保留远端。'),
          P('远端作业在渲染或训练前验证实际 Ceph 挂载、可写路径、PVC 可用容量和节点根盘余量；下载与框架缓存、临时路径也指向 Ceph。四个最终 COMBO 闭环作业均以退出码 0 完成，未释放或回收无关 GPU 资源。')]
story += section('9. 下一步实验门槛')
story += [P('先找到能由队友私有 RGB 改变正确下一步动作的 COMBO 状态，并遮蔽规划器的对手全局结构化信息。在相同初始状态下比较正确消息、错误/打乱消息、固定裁图和静默，再评估较多场景的完成率、步数、字节与视觉计算。TeamCraft 则应先让模型在留出场景的接收者动作上明确超越中心裁图和请求打乱，再开展多步放置。')]
story += [Spacer(1, 7),
          P('相关论文：AdaLoop (arXiv:2610.21323)；TeamCraft (arXiv:2412.05255)；COMBO (arXiv:2404.10775)。', SMALL)]


if __name__ == '__main__':
    Report(OUT).build(story)
    print(OUT)
