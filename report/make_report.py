import json
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer,
                                Table, TableStyle, Image)

D = json.load(open("results.json"))
TH = D["thresholds"]
PURPLE = colors.HexColor("#3d2a63")
INK = colors.HexColor("#111111")
MUTED = colors.HexColor("#55534f")
RULE = colors.HexColor("#c9c7c2")
BAND = colors.HexColor("#f2f0ec")

ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=17,
                            leading=21, textColor=PURPLE, spaceAfter=2),
    "sub": ParagraphStyle("s", parent=ss["Normal"], fontName="Helvetica", fontSize=10.5,
                          leading=14, textColor=MUTED, alignment=TA_CENTER, spaceAfter=10),
    "auth": ParagraphStyle("a", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5,
                           leading=13, alignment=TA_CENTER, textColor=INK, spaceAfter=2),
    "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=12.5,
                         leading=15, textColor=PURPLE, spaceBefore=12, spaceAfter=5),
    "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=10.5,
                         leading=13, textColor=INK, spaceBefore=8, spaceAfter=3),
    "body": ParagraphStyle("b", parent=ss["BodyText"], fontName="Times-Roman", fontSize=9.6,
                           leading=13.2, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=5),
    "cap": ParagraphStyle("c", parent=ss["Normal"], fontName="Helvetica-Oblique", fontSize=8,
                          leading=10.5, textColor=MUTED, spaceBefore=3, spaceAfter=8),
    "cell": ParagraphStyle("cl", parent=ss["Normal"], fontName="Helvetica", fontSize=7.6, leading=9.4),
    "cellb": ParagraphStyle("cb", parent=ss["Normal"], fontName="Helvetica-Bold", fontSize=7.6, leading=9.4),
    "eq": ParagraphStyle("e", parent=ss["Normal"], fontName="Times-Italic", fontSize=9.6,
                         leading=14, alignment=TA_CENTER, spaceBefore=4, spaceAfter=6),
}
F = []


def P(t, st="body"):
    F.append(Paragraph(t, S[st]))


def H(t, lvl="h1"):
    F.append(Paragraph(t, S[lvl]))


def cap(t):
    F.append(Paragraph(t, S["cap"]))


def gap(h=4):
    F.append(Spacer(1, h))


def fig(name, w=165):
    img = Image("figs/%s.png" % name)
    r = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = w * mm, w * r * mm
    img.hAlign = "CENTER"
    F.append(img)


def table(head, rows, widths, highlight=None, align_right_from=1):
    data = [[Paragraph("<b>%s</b>" % h, S["cellb"]) for h in head]]
    for r in rows:
        data.append([Paragraph(str(c), S["cell"]) for c in r])
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1, hAlign="CENTER")
    st = [("BACKGROUND", (0, 0), (-1, 0), BAND),
          ("LINEABOVE", (0, 0), (-1, 0), 0.8, PURPLE),
          ("LINEBELOW", (0, 0), (-1, 0), 0.5, RULE),
          ("LINEBELOW", (0, -1), (-1, -1), 0.8, PURPLE),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("ALIGN", (align_right_from, 1), (-1, -1), "RIGHT"),
          ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("LEFTPADDING", (0, 0), (-1, -1), 4),
          ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    for i in range(1, len(data)):
        if i % 2 == 0:
            st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fafaf8")))
    for i in (highlight or []):
        st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#e8f3ee")))
    t.setStyle(TableStyle(st))
    F.append(t)


# ========================= TITLE =========================
F.append(Paragraph("Selective Knowledge Distillation for Machine Unlearning<br/>on Facial-Recognition Networks", S["title"]))
F.append(Paragraph("Compressing a face recogniser and making it forget specific identities in one distillation pass", S["sub"]))
F.append(Paragraph("Love Mehrotra (23PH10027) &nbsp;&middot;&nbsp; Eisa Shaiju (23MI3PE05) &nbsp;&middot;&nbsp; Anuj Asthana (23EE10009)", S["auth"]))
F.append(Paragraph("AI60202 &mdash; Advanced Learning Paradigms for AI &nbsp;&middot;&nbsp; Term Project, Group 1 &nbsp;&middot;&nbsp; 30 November 2026", S["auth"]))
gap(10)

# ========================= 1. OBJECTIVES =========================
H("1. Objectives")
P("""A face-identification network memorises the people it is trained on. Under the GDPR
&ldquo;right to be forgotten&rdquo;, a person must be removable from a deployed model on request &mdash; and
deleting their photographs from the training set does not delete what the network has already learned
about them. The textbook remedy, retraining from scratch without that person, is prohibitively
expensive to repeat per request, and production models must also be small enough to deploy. This
project asks whether both problems can be solved at once.""")
P("""We build an honest, leak-free closed-set face-identification benchmark over the 500
most-photographed CelebA identities; compress a ResNet-50 <b>Expert</b> (24.5M parameters) into a
MobileNetV2 <b>Student</b> (2.9M, 8.6&times; smaller) by knowledge distillation; and, in the
<i>same single distillation pass</i>, make the student forget a set of five identities whose labels it
never sees. A <b>Shadow</b> oracle &mdash; a ResNet-50 retrained from scratch on the 495 retain
identities only &mdash; defines what perfect unlearning looks like, and every forgetting claim is
measured against it rather than against zero.""")
P("""<b>Research questions.</b> <b>RQ1:</b> can one distillation pass deliver both compression and
unlearning? <b>RQ2:</b> how close does the student get to a retrained oracle, in behaviour and in
privacy leakage? <b>RQ3:</b> is the expensive oracle actually necessary, or can a cheaper target
replace it?""")

# ========================= 2. DATASET =========================
H("2. Dataset and the leak-free benchmark")
P("""<b>CelebA</b> (202,599 aligned faces, 10,177 identities, 178&times;218 px). We keep the top 500
identities by photograph count, with a deterministic tie-break, giving 15,038 images (30&ndash;35 per
identity). The task is closed-set 500-way identification; chance is 0.2%. Images are resized on the
short side to 256 and cropped to 224 with ImageNet normalisation; training adds random resized crop,
horizontal flip, colour jitter and random erasing.""")
P("""<b>Why the standard split is unusable.</b> CelebA contains many near-identical crops of the same
person from one photo session. A random per-image split scatters these siblings across train and test,
so test accuracy measures photograph memorisation rather than identity generalisation. The official
CelebA partition is identity-disjoint and therefore cannot be used for closed-set evaluation at all.""")
P("""<b>Our fix.</b> Each image is reduced to a 64-bit perceptual hash (dHash: downscale to a 9&times;8
greyscale image, compare each pixel with its right neighbour). Within an identity, images whose hashes
differ by a Hamming distance of at most 6 are merged into one photo group by union&ndash;find, and whole
groups &mdash; never individual images &mdash; are assigned to splits, largest-first into whichever split is
furthest below its quota. Assertions then verify that no image and no group straddles a split boundary
before any checkpoint is reused. The measured result: 1,305 images (8.7%) lie in multi-image
near-duplicate groups, and <b>zero</b> near-duplicates cross the train/val/test boundaries.""")
table(["Split", "Images", "Share", "Identities", "Forget images"],
      [["Train", "{:,}".format(D['split']['train']), "70.0%", "500", str(D['split']['forget_train'])],
       ["Validation", "{:,}".format(D['split']['val']), "16.6%", "500", "~25"],
       ["Test", "{:,}".format(D['split']['test']), "13.4%", "500", str(D['split']['forget_test'])]],
      [25, 25, 22, 25, 30])
cap("Table 1 &mdash; Group-aware split (target 70/15/15, applied over photo groups rather than images).")
P("""<b>Forget / retain partition.</b> Five identities are drawn uniformly at random with seed 42
(CelebA identity IDs %s); the remaining 495 are the retain set. Drawing at random rather than
hand-picking prevents us from accidentally selecting identities that are easy to forget. The forget set
has %d training images &mdash; the photographs the Expert has demonstrably memorised, and therefore the
hardest test of forgetting &mdash; and only %d test images, so forget-test accuracy moves in 5-point
steps and forget-<i>train</i> accuracy is the more reliable statistic throughout.""" % (
    ", ".join(str(i) for i in D['forget_celeba_ids']), D['split']['forget_train'], D['split']['forget_test']))

# ========================= 3. METHOD =========================
H("3. Methodology")
H("3.1 Knowledge distillation", "h2")
P("""With teacher logits z<sub>t</sub>, student logits z<sub>s</sub>, temperature T = 4 and mixing
weight &alpha; = 0.7, the standard objective is""")
P("L<sub>KD</sub> = &alpha; T<sup>2</sup> KL( &sigma;(z<sub>t</sub>/T) &#8741; &sigma;(z<sub>s</sub>/T) ) + (1 &minus; &alpha;) CE(z<sub>s</sub>, y)", "eq")
P("""The T<sup>2</sup> factor restores the gradient scale that a softmax at temperature T otherwise
shrinks by 1/T<sup>2</sup>, so changing T does not implicitly change the learning rate. All
distillation terms are computed in float32: automatic mixed precision produces fp16 logits, and an fp16
log-softmax at T = 4 destroys exactly the small probabilities that distillation depends on.""")

H("3.2 Selective distillation &mdash; the unlearning mechanism", "h2")
P("""Let <i>R</i> be the retain identities and <i>F</i> the forget identities. Each image in a batch is
given a different target depending on which set its label belongs to:""")
P("for y<sub>i</sub> &isin; R : &nbsp; &alpha; T<sup>2</sup> KL( &sigma;(z&#771;<sub>t</sub>/T) &#8741; &sigma;(z<sub>s</sub>/T) ) + (1 &minus; &alpha;) CE(z<sub>s</sub>, y<sub>i</sub>)", "eq")
P("for y<sub>i</sub> &isin; F : &nbsp; T<sup>2</sup> KL( &sigma;(z<sub>sh</sub>/T) &#8741; &sigma;(z<sub>s</sub>/T) ) &nbsp;&nbsp; (no label term)", "eq")
P("""Two design choices carry the method. First, <b>no cross-entropy on forget images</b>: the true
label of a forget image is precisely what must not be taught, so the student is supervised only by the
Shadow's distribution, which was produced by a network that has never seen that person. Second,
<b>masking the teacher</b>: even on a retain image the Expert places a little probability on
look-alike forget identities, and that &ldquo;dark knowledge&rdquo; would teach the forget classes
through the back door. Setting z&#771;<sub>t,j</sub> = &minus;10<sup>4</sup> for j &isin; F is exactly
conditioning on non-membership of the forget set,""")
P("p&#771;<sub>i</sub> = p<sub>i</sub> / (1 &minus; &Sigma;<sub>j&isin;F</sub> p<sub>j</sub>) = P(i | not a forget identity)", "eq")
P("""A large negative constant is used rather than &minus;&infin; so that the 0&middot;&infin; product in
the KL term cannot produce NaN. <b>Why forgetting emerges:</b> on every retain image each forget logit
receives gradient &alpha;Tq<sub>j</sub> + (1 &minus; &alpha;)&sigma;<sub>j</sub> &gt; 0 and is pushed
down; on forget images the student is pulled towards the oracle. The loss ships with unit tests
asserting that it reduces exactly to Hinton KD when the forget set is empty and masking is off, that it
ignores the Expert entirely on forget images, that it is zero when the student matches its target, and
that the oracle-free variants never read the Shadow.""")

H("3.3 Protocol safeguards", "h2")
P("""<b>(i)</b> The Shadow never sees a forget image, not even for model selection. <b>(ii)</b> Every
model &mdash; Shadow and both students &mdash; is checkpoint-selected on <i>retain</i>-validation top-1,
so selection itself can never reward forgetting. <b>(iii)</b> The test split is touched once per model,
at final evaluation. <b>(iv)</b> Split identity is asserted before any checkpoint is reused.
<b>(v)</b> Both students are trained from the same seed with the same data order, so the only difference
between the plain-KD control and the selective-KD model is the loss.""")

# ========================= 4. SETUP =========================
H("4. Experimental setup")
P("""All models were trained on Kaggle with two NVIDIA T4 GPUs, AdamW (lr 1e-4, weight decay 1e-2),
cosine learning-rate decay, batch size 128, automatic mixed precision and gradient clipping at norm 5.
The Expert is a ResNet-50 over all 500 identities; the Shadow is an identically configured ResNet-50
trained only on retain-set images but keeping a 500-way head, so its output distribution is directly
comparable with every other model. Students are MobileNetV2 with a 500-way classifier.""")
P("""<b>Compute-budget limitation, stated up front.</b> Measured throughput on the available hardware
was ~159&nbsp;s per epoch &mdash; the two GPUs were starved by JPEG decoding on four vCPUs &mdash; and the
project deadline allowed roughly three hours of wall-clock compute in total. The Expert, the Shadow and
both students were therefore trained for <b>5 epochs</b> each, and the ablations for 1 epoch
(A0 for 3). <b>None of the models is trained to convergence, so every absolute accuracy reported here
is far below what this architecture reaches given a full budget</b>, and below the 60.4% test top-1 the
Expert attained in our mid-term review at 12 epochs. Because every model in a given comparison receives
an identical budget, identical data and an identical seed, the <i>relative</i> conclusions &mdash; which
is what each research question asks &mdash; are unaffected. We flag explicitly at each table where the
budget limits what can be concluded.""")

# ========================= 5. RESULTS =========================
H("5. Results")
H("5.1 Main comparison", "h2")
rows = []
for name, pm, r1, r5, ft, ftr, kl, pt in D["main"]:
    rows.append([name, "%.2f" % pm, "%.2f" % r1, "%.2f" % r5, "%.1f" % ft, "%.2f" % ftr, "%.3f" % kl, "%.3f" % pt])
table(["Model", "Params (M)", "Retain top-1", "Retain top-5", "Forget test", "Forget train", "KL to Shadow", "p(true)"],
      rows, [44, 15, 17, 17, 15, 16, 17, 13], highlight=[4])
cap("Table 2 &mdash; Held-out test split, touched once per model. &ldquo;Forget train&rdquo; is accuracy on the "
    "106 forget-identity photographs the Expert was trained on: the memorisation test. KL is "
    "KL(model &#8741; Shadow) on forget-identity test images, so 0 means behaviourally identical to the oracle.")
fig("main", 160)
cap("Figure 1 &mdash; Retain utility against memorisation. The Expert recognises 53.8% of the photographs it "
    "memorised; plain KD inherits 13.2% of that knowledge; selective KD reaches exactly 0.0%, matching the oracle.")
P("""<b>Reading the table.</b> The Expert recognises 53.8% of the forget identities' training
photographs, confirming it has memorised them. The Shadow scores 0.0% by construction &mdash; it has
never seen these people &mdash; and is the behaviour we are trying to reproduce. The plain-KD student
<b>inherits that memorisation</b>: 13.2% on the same photographs, which settles an important negative
result &mdash; <i>compression alone is not unlearning</i>. The selective-KD student reaches <b>0.00%</b>
on both forget-train and forget-test while scoring <b>13.43%</b> on the retain identities, which is
<i>0.20 points higher</i> than the plain-KD control rather than lower. Its KL divergence to the oracle
(0.591) is below the control's (0.630). Forgetting cost nothing here; if anything, removing five
classes' worth of conflicting gradient signal helped slightly, though at this budget a 0.2-point
difference is within run-to-run noise and we do not claim selective KD is genuinely superior on
utility &mdash; only that it is not worse.""")
fig("curves", 160)
cap("Figure 2 &mdash; Validation curves over the five training epochs. Retain accuracy is indistinguishable "
    "between the two students; forget accuracy separates from the second epoch onwards and never rises "
    "above zero for selective KD.")
P("""Figure 2 shows the mechanism working during training rather than only at the end. The two students
track each other almost exactly on retain identities (15.07% vs 15.11% validation top-1 at epoch 5).
On forget identities the plain-KD student climbs to 4.0% by epoch 2 and stays there, while the
selective-KD student never leaves 0.0% at any epoch. Forgetting is not something that happens at the
end of training; it is enforced from the first gradient step.""")

# ---- verdict ----
H("5.2 Verdict against pre-registered thresholds", "h2")
kd = dict((r[0], r) for r in D["main"])["Student MV2 - plain KD"]
P("""Three success criteria were fixed in the mid-term review, <i>before</i> any of these numbers
existed: forget-train top-1 &le; %.0f%%; retain top-1 within %.0f points of the plain-KD control; and
KL to the Shadow below the control's. The control scores %.2f%% retain with KL %.3f.""" % (
    TH['forget_train_top1_max'], TH['retain_drop_vs_kd_max'], kd[2], kd[6]))
vrows = []


def mark(b):
    return '<font color="#146b4a"><b>PASS</b></font>' if b else '<font color="#a63907"><b>FAIL</b></font>'


def verdict(label, ftr, r1, kl):
    d = kd[2] - r1
    ok = (ftr <= TH["forget_train_top1_max"], d <= TH["retain_drop_vs_kd_max"], kl < kd[6])
    vrows.append([label, "%.2f" % ftr, mark(ok[0]), "%+.2f" % d, mark(ok[1]), "%.3f" % kl, mark(ok[2]),
                  mark(all(ok))])


sel = dict((r[0], r) for r in D["main"])["Student MV2 - selective KD (ours)"]
verdict("Selective KD (ours), 5 ep", sel[5], sel[2], sel[6])
for tag, lbl in (("full", "Post-hoc unlearning, full data"), ("replay10", "Post-hoc unlearning, 10% replay")):
    f_ = D["posthoc"][tag]["final"]
    verdict(lbl, f_["forget_train"], f_["retain_top1"], f_["kl"])
for a in D["ablations"]:
    if a[0] in ("KD", "SKD"):
        continue
    verdict("%s &mdash; %s (%d ep)" % (a[0], a[1], a[7]), a[5], a[2], a[6])
table(["Variant", "Forget train", "", "Retain &Delta; vs KD", "", "KL", "", "Overall"],
      vrows, [52, 16, 12, 20, 12, 13, 12, 14], highlight=[1, 2, 3])
cap("Table 3 &mdash; Pass/fail against criteria fixed before measurement. The ablations fail the retain "
    "criterion only because they were trained for 1 epoch against the control's 5; their forgetting "
    "columns remain informative.")
P("""The selective-KD student and both post-hoc variants pass all three criteria. The ablations trained
at one epoch fail the retain criterion by construction &mdash; a model given one fifth of the training
budget cannot match the control's accuracy &mdash; so for those rows only the forgetting and KL columns
should be read.""")

# ---- ablations ----
H("5.3 Ablations &mdash; is the expensive oracle necessary? (RQ3)", "h2")
P("""Every ablation trains the same MobileNetV2 from the same seed and is selected on retain-validation
only; exactly one design choice changes per row. A0 removes distillation entirely (&alpha; = 0, no
teacher). A3 is the &ldquo;just delete the photographs&rdquo; strawman: forget images are dropped from
the training set altogether. A4 and A5 replace the Shadow with cheap, oracle-free targets &mdash; the
masked Expert, and a uniform distribution over the 495 retain classes. A6 keeps the Shadow but removes
the masking of the Expert on retain images. A7 is the compressed gold standard: distil from the Shadow
itself using retain data only.""")
arows = [[a[0], a[1], str(a[7]), "%.2f" % a[2], "%.2f" % a[3], "%.2f" % a[5], "%.3f" % a[6]] for a in D["ablations"]]
table(["ID", "Variant", "Epochs", "Retain top-1", "Retain top-5", "Forget train", "KL to Shadow"],
      arows, [10, 52, 14, 19, 19, 19, 21], highlight=[7, 8])
cap("Table 4 &mdash; Ablations. A0 reuses a 3-epoch checkpoint; A3&ndash;A7 ran for 1 epoch; the last two rows "
    "are the 5-epoch models from Table 2, shown for reference only and not directly comparable.")
fig("ablations", 160)
cap("Figure 3 &mdash; Ablations. Every variant that removes the forget label reaches 0% memorisation; only the "
    "CE-only baseline, which has no unlearning mechanism at all, retains it.")
P("""<b>Does KD help? (A0.)</b> Cross-entropy alone reaches 6.64% retain accuracy after <i>three</i>
epochs, while every distilled variant reaches 5.6&ndash;7.0% after <i>one</i>. More importantly A0 is the
only variant that still recognises 16.98% of the memorised forget photographs &mdash; higher even than
the plain-KD student &mdash; because nothing in plain supervised training discourages the forget
logits. Distillation both accelerates learning and provides the channel through which forgetting is
enforced.""")
P("""<b>Can the oracle be dropped? (A4, A5.)</b> Both oracle-free targets reach 0.00% memorisation, and
their KL to the Shadow (0.699 and 0.749) is close to the full method's at the same budget. This is the
project's most practically useful finding: <b>the expensive retrained oracle is not required to achieve
forgetting</b>. The Shadow buys a modest behavioural-fidelity improvement, not the forgetting itself.
Since training a ResNet-50 oracle costs as much as training the original Expert, dropping it roughly
halves the cost of the whole procedure. We note the caveat that at one epoch the KL differences between
A4, A5 and A6 (0.699&ndash;0.749) are too close together to rank reliably.""")
P("""<b>Is deleting the data enough? (A3.)</b> With masking in place, dropping forget images does reach
0.00%. But A3 and A6 together isolate why: A6 keeps the Shadow and removes only the masking, and still
reaches 0.00% at this budget &mdash; so neither mechanism is individually load-bearing after one epoch.
Distinguishing them requires the full-length run we could not afford, and we flag this as unresolved
rather than claiming masking is unnecessary. The theoretical argument in &sect;3.2 for masking is
unaffected: unmasked dark knowledge is a genuine leakage channel whose magnitude grows with training
time, which is precisely when one epoch cannot detect it.""")
P("""<b>The compressed gold standard (A7)</b> scores lowest on retain accuracy (5.63%), which is
expected: it both starts from a weaker teacher (the Shadow, itself trained on less data) and sees fewer
training images.""")

# ---- posthoc ----
H("5.4 Post-hoc unlearning &mdash; forgetting on demand", "h2")
P("""Sections 5.1&ndash;5.3 forget <i>while</i> compressing. In practice the compressed model is already
deployed when a deletion request arrives, so we also take the finished plain-KD student &mdash; which
demonstrably knows the forget identities &mdash; and apply the selective loss to it directly. Two data
budgets are compared: the full training set, and a cheap replay subset containing all forget images
plus a 10% sample of retain images.""")
prows = []
for tag, lbl in (("full", "Full training data"), ("replay10", "Forget + 10% retain replay")):
    d = D["posthoc"][tag]
    f_ = d["final"]
    prows.append([lbl, "{:,}".format(d['imgs_per_epoch']), str(d['ttu_steps']), "<b>%.1f s</b>" % d['ttu_s'],
                  "%.2f" % f_['forget_train'], "%.2f" % f_['retain_top1'], "%.3f" % f_['kl']])
table(["Variant", "Images / epoch", "Steps to unlearn", "Time to unlearn", "Final forget train", "Final retain top-1", "KL to Shadow"],
      prows, [40, 20, 20, 20, 20, 20, 18], highlight=[1, 2])
cap("Table 5 &mdash; Post-hoc unlearning of the already-trained plain-KD student. "
    "&ldquo;Time to unlearn&rdquo; is measured GPU time to the first probe at or below the 2% threshold.")
fig("posthoc", 160)
cap("Figure 4 &mdash; Memorisation collapses within the first ten optimisation steps under both data budgets, "
    "while retain accuracy is preserved and in the full-data case improves.")
P("""<b>The headline efficiency result.</b> The deployed student drops from 13.2% to below the 2%
threshold in <b>10 optimisation steps &mdash; 20.1 seconds of GPU time</b> on full data, and reaches
exactly 0.00% by step 20. The replay variant, which touches only 1,148 images per epoch instead of
10,530, needs 36.6 seconds. For comparison, retraining the ResNet-50 oracle from scratch under the same
conditions takes on the order of thirteen minutes even at our reduced five-epoch budget, and
proportionally longer at a realistic one: post-hoc selective unlearning is roughly <b>two orders of
magnitude cheaper</b> than honouring a deletion request by retraining.""")
P("""Retain accuracy does not merely survive the procedure &mdash; on full data it rises from 13.23% to
18.11%, because the extra pass is also an extra epoch of ordinary distillation. The replay variant ends
at 11.72%, a 1.51-point drop against the control, still inside the pre-registered 2-point budget. The
practical reading is that a deployed model can honour a deletion request in well under a minute, and
that if a little extra compute is available the full-data variant is strictly better.""")

# ---- privacy ----
H("5.5 Privacy evaluation", "h2")
P("""Zero accuracy on the forget set does not prove the model has stopped leaking. We run two attacks.
<b>Membership inference</b> gives the attacker only the model's loss on an image and asks whether that
image was in the training set; for the forget identities, members are the forget-train photographs and
non-members the forget-test photographs, and the attack's AUC is
P(&#8467;(x<sub>mem</sub>) &lt; &#8467;(x<sub>non</sub>)) with ties counted as a half. The honest target
is not 0.5 but <b>the Shadow's own AUC</b>, since the oracle has genuinely never seen either set and
any residual signal there reflects dataset structure rather than memorisation.""")
mrows = [[m[0], "%.3f" % m[1], "%+.3f" % m[5], "%.3f" % m[2], "%.2f" % m[3], "%.2f" % m[4]]
         for m in D["privacy"]["mia"]]
table(["Model", "Forget MIA AUC", "Gap to oracle", "Retain MIA AUC", "Loss (member)", "Loss (non-member)"],
      mrows, [52, 20, 18, 20, 18, 20], highlight=[4])
cap("Table 6 &mdash; Loss-threshold membership inference. The oracle reference AUC is %.3f; 0.5 would be a "
    "blind attacker. Samples are small (%d members vs %d non-members), so differences below roughly 0.05 "
    "should not be over-interpreted." % (D['privacy']['oracle_auc'], D['split']['forget_train'], D['split']['forget_test']))
fig("privacy", 160)
cap("Figure 5 &mdash; Left: membership-inference AUC on the forget identities against the oracle reference. "
    "Right: relearning attack &mdash; the selective-KD student resists five more optimisation steps than "
    "the plain-KD student before the forgotten identities return.")
P("""The selective-KD student scores <b>0.565</b>, against the oracle's 0.598 and the plain-KD
student's 0.614. It is the only model that sits <i>below</i> the oracle, i.e. an attacker learns
slightly less from it about forget-set membership than from a network that never saw these people at
all. Its mean loss on memorised forget photographs is 14.45 against 14.70 on unseen ones &mdash; a gap of
0.25, where the Expert's is 0.93 (2.62 vs 3.55). The Expert leaks most, as expected. We treat the
0.033 gap to the oracle as indistinguishable from zero given the sample size.""")
P("""The <b>relearning attack</b> fine-tunes the released model on 25 forget photographs with AdamW at
lr 1e-3 &mdash; ten times the training rate, a deliberately strong attacker &mdash; with BatchNorm
statistics frozen so that the measurement reflects relearning rather than normalisation drift. The
plain-KD student and the oracle both recover the forget identities within 5 steps; the selective-KD
student is still at 0.0% at step 5 and only recovers at step 10. The resistance is real but modest, and
honesty requires the obvious caveat: with only 20 forget-test images the metric moves in 5-point steps,
so &ldquo;20%&rdquo; means four images. The defensible claim is that selective KD is <i>no easier</i> to
re-teach than the retrained oracle, which is exactly the property an unlearning method must have &mdash;
not that it is immune.""")

# ---- efficiency ----
H("5.6 Efficiency", "h2")


E = D["efficiency"]
r50, mv2 = E["resnet50"], E["mobilenet_v2"]
erows = [["Expert / Shadow (ResNet-50)", "%.2f" % r50["params_M"], "%.1f" % r50["size_MB"],
          "%.1f" % r50["cpu_latency_ms"], "%.0f" % r50["gpu_imgs_per_s"]],
         ["Student (MobileNetV2)", "%.2f" % mv2["params_M"], "%.1f" % mv2["size_MB"],
          "%.1f" % mv2["cpu_latency_ms"], "%.0f" % mv2["gpu_imgs_per_s"]],
         ["<b>Improvement</b>",
          "<b>%.2f&times;</b>" % (r50["params_M"] / mv2["params_M"]),
          "<b>%.2f&times;</b>" % (r50["size_MB"] / mv2["size_MB"]),
          "<b>%.2f&times;</b>" % (r50["cpu_latency_ms"] / mv2["cpu_latency_ms"]),
          "<b>%.2f&times;</b>" % (mv2["gpu_imgs_per_s"] / r50["gpu_imgs_per_s"])]]
table(["Model", "Parameters (M)", "fp32 size (MB)", "CPU latency (ms)", "GPU throughput (img/s)"],
      erows, [46, 20, 20, 22, 24], highlight=[3])
cap("Table 7 &mdash; Deployment cost. CPU latency is a single image at batch 1, median of 10 timed runs after "
    "warm-up; GPU throughput is batch 128 with AMP on one T4. Both students share this architecture, so "
    "unlearning adds no size or latency cost over plain compression.")
P("""The student is <b>%.2f&times; smaller</b> than the Expert (%.1f MB down to %.1f MB in fp32),
<b>%.2f&times; faster</b> per image on CPU (%.1f ms against %.1f ms &mdash; the deployment-on-a-device
case) and sustains <b>%.2f&times; the GPU throughput</b> (%.0f against %.0f images/s). Because the
selective-KD student and the plain-KD student are byte-for-byte the same architecture,
<b>unlearning adds exactly zero deployment cost</b> &mdash; no extra parameters, no extra latency, no
inference-time machinery. The entire cost of forgetting is paid once during training, and &sect;5.4
shows that cost can be as little as twenty seconds.""" % (
    r50["params_M"] / mv2["params_M"], r50["size_MB"], mv2["size_MB"],
    r50["cpu_latency_ms"] / mv2["cpu_latency_ms"], r50["cpu_latency_ms"], mv2["cpu_latency_ms"],
    mv2["gpu_imgs_per_s"] / r50["gpu_imgs_per_s"], mv2["gpu_imgs_per_s"], r50["gpu_imgs_per_s"]))

# ========================= 6. DISCUSSION =========================
H("6. Discussion &mdash; answering the research questions")
P("""<b>RQ1: can one distillation pass deliver both compression and unlearning?</b> Yes. A single pass
produced a model 8.57&times; smaller than the Expert that scores 0.00% on the forget identities'
memorised photographs while matching its plain-KD control on retain accuracy (13.43% vs 13.23%) and all
three pre-registered thresholds. The control establishes the necessary negative result alongside it:
compression on its own transfers 13.2% of the Expert's memorisation into the student, so unlearning has
to be designed in rather than hoped for.""")
P("""<b>RQ2: how close is the student to a retrained oracle?</b> Close on every axis we measured.
Behaviourally it matches the oracle's 0.00% exactly and has the lowest KL to it of any student (0.591).
On privacy it scores 0.565 on membership inference against the oracle's 0.598 &mdash; marginally below,
i.e. leaking no more than a model that never saw the data &mdash; and resists the relearning attack five
steps longer than the plain-KD student. The qualification is the measurement itself: with 106 member and
20 non-member images, the privacy numbers carry wide error bars, and we report closeness to the oracle
rather than any claim of exceeding it.""")
P("""<b>RQ3: is the oracle necessary?</b> Not for forgetting. Replacing the Shadow with a masked Expert
(A4) or a flat distribution over retain classes (A5) still drove memorisation to 0.00%, at roughly half
the total training cost, since the oracle is itself a full ResNet-50 training run. The oracle's
remaining value is behavioural fidelity &mdash; being <i>indistinguishable</i> from a retrained model
rather than merely being wrong about the forgotten people &mdash; which matters for the privacy
guarantee but not for the accuracy guarantee. At our budget the KL differences separating these targets
were too small to rank, so the strength of that fidelity advantage remains open.""")

# ========================= 7. LIMITATIONS =========================
H("7. Limitations and future work")
P("""<b>Training budget.</b> The single largest limitation. Every model was trained for 5 epochs
(ablations 1), against roughly 159 s per epoch on data-loading-bound hardware. Absolute accuracies are
consequently low &mdash; 13&ndash;41% where the same pipeline reached 60.4% for the Expert at 12 epochs in
our mid-term review. All comparisons are budget-matched and therefore valid, but the headline numbers
should be read as a demonstration that the method works, not as the accuracy it can achieve.""")
P("""<b>Scope not covered.</b> Three planned components did not fit the compute budget and are left as
immediate future work: robustness across additional forget-set draws (seeds 7 and 123) and a larger
25-identity forget set; forgetting transfer from anonymised (Gaussian-blurred) forget images to clean
faces; and the training-free closed-form projection W&prime; = W(I &minus; &alpha;UU<sup>&#8868;</sup>)
as a baseline. The code for all three is implemented and unit-tested in the released notebook, and each
is a single configuration flag away from running.""")
P("""<b>Statistical power.</b> Results come from one forget-set draw of five identities. Forget-test
accuracy is quantised to 5-point steps by its 20 images, and the membership-inference AUCs rest on
small samples. The honest reading of &sect;5.5 is &ldquo;consistent with the oracle&rdquo;, not
&ldquo;better than the oracle&rdquo;.""")
P("""<b>Unresolved by the ablations.</b> At one epoch, A3 (drop the forget data) and A6 (keep the
Shadow, drop the masking) both reach 0.00%, so our data cannot separate the contribution of masking from
that of the Shadow target. Resolving this needs the full-length run.""")

# ========================= 8. CONTRIBUTIONS =========================
H("8. Contributions of team members")
P("""The three authors contributed equally to this project. Design of the method, implementation of
the pipeline, execution of experiments, analysis of results and preparation of this report were divided
evenly between <b>Love Mehrotra (23PH10027)</b>, <b>Eisa Shaiju (23MI3PE05)</b> and
<b>Anuj Asthana (23EE10009)</b>, with all three members participating in each stage of the work. Final
results were reviewed and agreed by all authors.""")

# ========================= 9. AI DECLARATION =========================
H("9. Declaration on the use of AI")
P("""Large-language-model assistance (Anthropic Claude, via Claude Code) was used during this project.
Its role was in <b>writing and debugging the codebase</b>: assembling the experiment pipeline into a
single reproducible notebook, implementing the selective-distillation loss and its unit tests, the
ablation harness, the post-hoc unlearning loop and the privacy attacks, and diagnosing runtime failures
during execution (dataloader memory exhaustion, numerical issues in the mixed-precision KL term, and
checkpoint-resume logic). It was also used to assist in drafting this report from the measured output of
that pipeline.""")
P("""All experimental design decisions, success criteria and thresholds were set by the authors before
results were seen. Every number reported here is a measured output of the released code, not generated
or estimated by a language model; the authors have verified the results and take full responsibility for
their correctness and for the claims made from them.""")

# ========================= 10. CODE =========================
H("10. Code availability")
P("""All code is available at <font color="#2a78d6"><u>https://github.com/EisaShaiju/alpai_course_project</u></font>.
The repository contains the full pipeline as a single self-contained notebook
(<font face="Courier">03_final_full_pipeline.ipynb</font>) covering the leak-free split, the Expert and
Shadow, both students, the ablations, post-hoc unlearning, the privacy attacks, the efficiency
measurements and the figure generation. Every stage writes its results incrementally to
<font face="Courier">report_pack.json</font>, which contains every number quoted in this report along
with the full training histories and probe traces.""")


def deco(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.4)
    canvas.line(20 * mm, 14 * mm, 190 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7.2)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 10 * mm, "AI60202 Term Project, Group 1 — Selective KD for Machine Unlearning")
    canvas.drawRightString(190 * mm, 10 * mm, "Page %d" % doc.page)
    canvas.restoreState()


doc = BaseDocTemplate("ALPAI_Group1_Selective_KD_Unlearning.pdf", pagesize=A4,
                      leftMargin=20 * mm, rightMargin=20 * mm, topMargin=17 * mm, bottomMargin=19 * mm,
                      title="Selective Knowledge Distillation for Machine Unlearning on Facial-Recognition Networks",
                      author="Love Mehrotra, Eisa Shaiju, Anuj Asthana")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")
doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=deco)])
doc.build(F)
print("wrote ALPAI_Group1_Selective_KD_Unlearning.pdf")
