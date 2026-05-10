"""
fix_equations.py
Populates the empty KEY EQUATIONS / PSEUDOCODE text box in Poster_Filled.pptx
with properly formatted Unicode math + pseudocode. Uses python-pptx high-level
API (no raw XML) to avoid lxml parse issues with special characters.
"""
import copy
from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from lxml import etree

# ── Colour palette ──────────────────────────────────────────────────────────
ACCENT  = RGBColor(0x25, 0x63, 0xA4)   # dark blue  – section headers
EQ_COL  = RGBColor(0x0F, 0x34, 0x60)   # navy       – equation runs
BODY    = RGBColor(0x1A, 0x1A, 0x2E)   # near-black – body / labels
CODE    = RGBColor(0x33, 0x33, 0x33)   # dark grey  – pseudocode
MUTED   = RGBColor(0x55, 0x55, 0x55)   # grey       – footnotes

# ── Content definition ──────────────────────────────────────────────────────
# Each row: (text, bold, italic, size_pt, indent_pt, colour, font_override)
# font_override=None -> "Calibri"; "math" -> "Cambria Math"
LINES = [
    # ── Section A ──────────────────────────────────────────────────────────
    ("A.  Temporal Encoding  (LSTM + Bahdanau Attention)", True,  False, 9.0,  0,  ACCENT, None),
    ("1.  LSTM hidden state update:",                      True,  False, 8.0, 10,  BODY,   None),
    ("h\u209c  =  LSTM( x\u209c ,  h\u209c\u208b\u2081 )", False, True, 8.0,  20, EQ_COL, "math"),
    ("2.  Temporal attention weights:",                    True,  False, 8.0, 10,  BODY,   None),
    ("e\u209c  =  W\u2090\u209c\u209c\u2099 \u00b7 h\u209c  +  b",    False, True,  8.0, 20, EQ_COL, "math"),
    ("\u03b1\u209c  =  exp(e\u209c)  /  \u03a3\u03c4 exp(e\u03c4)",   False, True,  8.0, 20, EQ_COL, "math"),
    ("3.  Context vector and node embedding:",             True,  False, 8.0, 10,  BODY,   None),
    ("c\u1d62  =  \u03a3\u209c ( \u03b1\u209c \u00b7 h\u209c )",        False, True, 8.0,  20, EQ_COL, "math"),
    ("z\u1d62  =  ReLU( LayerNorm( W \u00b7 c\u1d62  +  b ) )   \u2208  \u211d\u2076\u2074",
                                                           False, True,  8.0, 20, EQ_COL, "math"),

    # ── Section B ──────────────────────────────────────────────────────────
    ("",                                                   False, False, 4.0,  0,  BODY,   None),
    ("B.  Spatial Encoding  (Graph Attention Network)",    True,  False, 9.0,  0,  ACCENT, None),
    ("4.  Multi-head edge attention score (per head k):",  True,  False, 8.0, 10,  BODY,   None),
    ("a\u1d62\u2c7c  =  LeakyReLU( \u0101\u1d40 [ Wz\u1d62 || Wz\u2c7c || E\u1d62\u2c7c ] )",
                                                           False, True,  8.0, 20, EQ_COL, "math"),
    ("\u03b1\u1d62\u2c7c  =  softmax\u2c7c( a\u1d62\u2c7c )",           False, True,  8.0, 20, EQ_COL, "math"),
    ("z'\u1d62  =  ELU( concat\u1d4f [ \u03a3j \u03b1\u1d62\u2c7c\u1d4f Wz\u2c7c ] )   \u2208  \u211d\u00b9\u00b2\u2078",
                                                           False, True,  8.0, 20, EQ_COL, "math"),
    ("5.  GNN output with residual skip:",                 True,  False, 8.0, 10,  BODY,   None),
    ("z''\u1d62  =  ELU( GATConv\u2082( z'\u1d62, E\u1d62\u2c7c ) )   \u2208  \u211d\u2076\u2074",
                                                           False, True,  8.0, 20, EQ_COL, "math"),
    ("z\u1d52\u1d58\u1d57\u1d62  =  z''\u1d62  +  W\u209b\u1d4f\u1d62\u209a z\u1d62     \u2190 residual skip",
                                                           False, True,  8.0, 20, EQ_COL, "math"),
    ("6.  GNN correction term:",                           True,  False, 8.0, 10,  BODY,   None),
    ("g\u1d62  =  W\u1d33\u2099\u2099 \u00b7 z\u1d52\u1d58\u1d57\u1d62  +  b\u1d33\u2099\u2099",
                                                           False, True,  8.0, 20, EQ_COL, "math"),

    # ── Section C ──────────────────────────────────────────────────────────
    ("",                                                   False, False, 4.0,  0,  BODY,   None),
    ("C.  Hybrid Gated Fusion  (Final Prediction)",        True,  False, 9.0,  0,  ACCENT, None),
    ("7.  Isolated LSTM prediction:",                      True,  False, 8.0, 10,  BODY,   None),
    ("p\u1d62  =  W\u2095\u2091\u2090\u2091 \u00b7 z\u1d62  +  b\u2095\u2091\u2090\u2091",
                                                           False, True,  8.0, 20, EQ_COL, "math"),
    ("8.  Learnable gate  (bias init = -2.0, LSTM-first):",True,  False, 8.0, 10,  BODY,   None),
    ("Gate\u1d62  =  \u03c3( W\u1d33\u2090\u1d40\u2091 \u00b7 z\u1d62  -  2.0 )",
                                                           False, True,  8.0, 20, EQ_COL, "math"),
    ("9.  Final stabilised return prediction:",            True,  False, 8.0, 10,  BODY,   None),
    ("\u0177\u1d62  =  0.1  x  ( p\u1d62  +  Gate\u1d62 x g\u1d62 )", False, True, 9.0, 20, EQ_COL, "math"),
    ("  \u2192 Scale x0.1 stabilises gradients for return targets (+-0.05)",
                                                           False, False, 6.5, 20, MUTED,  None),

    # ── Section D – Pseudocode ──────────────────────────────────────────────
    ("",                                                   False, False, 4.0,  0,  BODY,   None),
    ("D.  Algorithm  (Forward Pass – Pseudocode)",         True,  False, 9.0,  0,  ACCENT, None),
    ("INPUT :  X  [B x N x T x F],  edge_index,  edge_attr",
                                                           False, False, 7.5, 10, CODE,   "mono"),
    ("OUTPUT:  y_pred  [B x N x 1]  (next-day returns)",  False, False, 7.5, 10, CODE,   "mono"),
    ("",                                                   False, False, 3.0,  0, BODY,   None),
    ("1:  Flatten X  ->  [B*N, T, F]",                    False, False, 7.5, 10, CODE,   "mono"),
    ("2:  z = LSTM_Attn(X_flat)         ->  [B*N, 64]   // 3-layer LSTM + attention",
                                                           False, False, 7.5, 10, CODE,   "mono"),
    ("3:  z = reshape(z, [B, N, 64])",                    False, False, 7.5, 10, CODE,   "mono"),
    ("4:  FOR each batch i:",                              False, False, 7.5, 10, CODE,   "mono"),
    ("5:      p_lstm = Linear_Head( z[i] )       // base prediction per company",
                                                           False, False, 7.5, 22, CODE,   "mono"),
    ("6:      gate   = sigmoid( Linear_Gate(z[i]) - 2.0 )  // learnable GNN weight",
                                                           False, False, 7.5, 22, CODE,   "mono"),
    ("7:      x_g   = ELU( GATConv1(z[i], edges, attrs) )  // [N, 128]",
                                                           False, False, 7.5, 22, CODE,   "mono"),
    ("8:      x_g   = ELU( GATConv2(x_g,  edges, attrs) )  // [N,  64]",
                                                           False, False, 7.5, 22, CODE,   "mono"),
    ("9:      x_g   = x_g + Linear_Skip(z[i])              // residual connection",
                                                           False, False, 7.5, 22, CODE,   "mono"),
    ("10:     g     = Linear_Out(x_g)                       // [N, 1]",
                                                           False, False, 7.5, 22, CODE,   "mono"),
    ("11:     y[i]  = 0.1 * (p_lstm + gate * g)            // gated fusion",
                                                           False, False, 7.5, 22, CODE,   "mono"),
    ("12: RETURN stack(y)   ->  [B, N, 1]",               False, False, 7.5, 10, CODE,   "mono"),
]

FONT_MAP = {
    None:   "Calibri",
    "math": "Cambria Math",
    "mono": "Courier New",
}

# ── Spacing constants (EMU = pt * 12700) ────────────────────────────────────
def pt2emu(pt):
    return int(pt * 12700)


def set_paragraph(para, text, bold, italic, size_pt, indent_pt, colour, font_key):
    """Configure a paragraph object via the high-level pptx API."""
    pPr = para._p.get_or_add_pPr()

    # Indentation
    marL = pt2emu(indent_pt)
    pPr.set('marL', str(marL))
    pPr.set('indent', '0')

    # Spacing before = 0 pt
    spcBef = etree.SubElement(pPr, qn('a:spcBef'))
    spcPts = etree.SubElement(spcBef, qn('a:spcPts'))
    spcPts.set('val', '0')

    if not text:
        # Empty paragraph — just set a run with a space so PowerPoint keeps the line height
        run = para.add_run()
        run.text = " "
        run.font.size = Pt(size_pt)
        return

    run = para.add_run()
    run.text = text
    rf = run.font
    rf.bold   = bold
    rf.italic = italic
    rf.size   = Pt(size_pt)
    rf.color.rgb = colour
    rf.name   = FONT_MAP.get(font_key, "Calibri")


def populate_equations(pptx_path: str, out_path: str):
    prs = Presentation(pptx_path)
    slide = prs.slides[0]

    # Shape index 73 = large empty box directly below the KEY EQUATIONS header
    target_shape = slide.shapes[73]
    tf = target_shape.text_frame
    tf.word_wrap = True

    # ── Remove all existing paragraphs ─────────────────────────────────────
    txBody = tf._txBody
    for p in txBody.findall(qn('a:p')):
        txBody.remove(p)

    # ── Add a paragraph for every line ─────────────────────────────────────
    from pptx.oxml import parse_xml
    from pptx.oxml.ns import nsmap

    for (text, bold, italic, size_pt, indent_pt, colour, font_key) in LINES:
        # Append a fresh <a:p> element
        new_p = parse_xml(
            '<a:p xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>'
        )
        txBody.append(new_p)

        # Wrap it as a python-pptx paragraph
        from pptx.text.text import _Paragraph
        para = _Paragraph(new_p, tf)
        set_paragraph(para, text, bold, italic, size_pt, indent_pt, colour, font_key)

    prs.save(out_path)
    print(f"[OK] Saved: {out_path}")


if __name__ == "__main__":
    populate_equations("Poster_Filled.pptx", "Poster_Filled.pptx")
