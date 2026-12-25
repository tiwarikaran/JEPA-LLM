from manim import *

config.background_color = "#0E1117"

class LykaArchitecture(Scene):
    def construct(self):
        # 1. Title
        title = Text("Lyka-39M • Hybrid Text-JEPA", font_size=34, weight=BOLD, color=WHITE)
        subtitle = Text("Next-Word Prediction + 32-Token Latent Forecasting", font_size=20, color=BLUE_C)
        header = VGroup(title, subtitle).arrange(DOWN, buff=0.15).to_edge(UP, buff=0.35)
        self.play(FadeIn(header, shift=DOWN * 0.2), run_time=0.8)

        # Helper to build sleek 3b1b-style cards
        def make_node(label, sub, color, width=3.4, height=1.05):
            box = RoundedRectangle(
                corner_radius=0.14, width=width, height=height,
                color=color, fill_color="#161B22", fill_opacity=0.95, stroke_width=2.5
            )
            t1 = Text(label, font_size=20, weight=BOLD, color=WHITE)
            t2 = Text(sub, font_size=14, color=color)
            txt = VGroup(t1, t2).arrange(DOWN, buff=0.08).move_to(box.get_center())
            return VGroup(box, txt)

        # 2. Input Tokens (Bottom)
        ctx_in = make_node("Visible Context", "480 tokens", BLUE_C, width=3.3, height=0.9)
        fut_in = make_node("Masked Future", "32 hidden tokens", RED_C, width=3.3, height=0.9)
        inputs = VGroup(ctx_in, fut_in).arrange(RIGHT, buff=1.6).to_edge(DOWN, buff=0.45)

        self.play(Create(ctx_in), Create(fut_in), run_time=0.9)

        # 3. Encoders (Middle)
        ctx_enc = make_node("Context Encoder", "30.2M • d=512 (RoPE+SwiGLU)", BLUE_C, width=3.5, height=1.0)
        ema_enc = make_node("EMA Teacher", "Stop-Grad Copy • d=512", RED_C, width=3.5, height=1.0)
        ctx_enc.next_to(ctx_in, UP, buff=0.85)
        ema_enc.next_to(fut_in, UP, buff=0.85)

        arr_c = GrowArrow(Arrow(ctx_in.get_top(), ctx_enc.get_bottom(), buff=0.08, color=BLUE_C, stroke_width=3))
        arr_f = GrowArrow(Arrow(fut_in.get_top(), ema_enc.get_bottom(), buff=0.08, color=RED_C, stroke_width=3))

        self.play(arr_c, arr_f, FadeIn(ctx_enc, shift=UP * 0.15), FadeIn(ema_enc, shift=UP * 0.15), run_time=1.0)

        # EMA dashed link
        ema_line = DashedLine(ctx_enc.get_right(), ema_enc.get_left(), buff=0.1, color=GREY_B, stroke_width=2)
        ema_lbl = Text("EMA", font_size=14, color=GREY_B).next_to(ema_line, UP, buff=0.06)
        self.play(Create(ema_line), FadeIn(ema_lbl), run_time=0.5)

        # 4. Dual Heads (Top)
        lm_head = make_node("Tied LM Head", "Next-Word Loss", BLUE_C, width=2.5, height=0.9)
        jepa_pred = make_node("JEPA Predictor", "4.7M • d=256", GOLD, width=2.7, height=0.9)
        tgt_vec = make_node("Target Vectors", "L2-Normed (32)", RED_C, width=2.6, height=0.9)

        lm_head.move_to(LEFT * 4.2 + UP * 1.45)
        jepa_pred.move_to(LEFT * 0.5 + UP * 1.45)
        tgt_vec.move_to(RIGHT * 3.5 + UP * 1.45)

        a1 = Arrow(ctx_enc.get_top() + LEFT * 0.6, lm_head.get_bottom(), buff=0.08, color=BLUE_C, stroke_width=3)
        a2 = Arrow(ctx_enc.get_top() + RIGHT * 0.6, jepa_pred.get_bottom(), buff=0.08, color=GOLD, stroke_width=3)
        a3 = Arrow(ema_enc.get_top(), tgt_vec.get_bottom(), buff=0.08, color=RED_C, stroke_width=3)

        self.play(
            GrowArrow(a1), GrowArrow(a2), GrowArrow(a3),
            FadeIn(lm_head, shift=UP * 0.15),
            FadeIn(jepa_pred, shift=UP * 0.15),
            FadeIn(tgt_vec, shift=UP * 0.15),
            run_time=1.0
        )

        # 5. Cosine Alignment Pulse between Predictor & Target
        align_line = DoubleArrow(jepa_pred.get_right(), tgt_vec.get_left(), buff=0.1, color=GREEN_C, stroke_width=3.5)
        align_txt = Text("Cosine Match", font_size=15, weight=BOLD, color=GREEN_C).next_to(align_line, UP, buff=0.06)

        self.play(Create(align_line), Write(align_txt), run_time=0.8)
        self.play(
            Indicate(jepa_pred, color=GOLD, scale_factor=1.05),
            Indicate(tgt_vec, color=GREEN_C, scale_factor=1.05),
            run_time=0.9
        )
        self.wait(1.2)
