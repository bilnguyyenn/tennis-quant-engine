"""Model accuracy report — held-out validation for all 4 models, on demand.

Answers "how do I know the model is accurate?" with numbers, never assertions.
Every figure is on matches the model never trained on:
  • ATP / WTA  — validated vs the Vegas/Pinnacle closing line (from training holdout).
  • ITF-M / ITF-W — validated vs the Elo-alone baseline (no market line exists for ITF).
Plus a live calibration check (does a predicted X% actually win X%?).

  python validate_models.py        # print the report
The app's "Model Accuracy Report" button calls report() and shows the same output.
"""

import json
import os
import warnings

warnings.filterwarnings('ignore')


def report():
    import joblib
    import numpy as np
    from sklearn.metrics import log_loss

    print("=" * 70)
    print("MODEL ACCURACY — all figures on HELD-OUT matches the model never trained on")
    print("=" * 70)

    # ── ATP / WTA: training holdout vs the market ──
    try:
        md = json.load(open(os.path.join('models', 'metadata.json')))
        print("\n📊 ATP / WTA  (vs the Vegas/Pinnacle closing line)")
        print(f"   {'tour':<6}{'model log-loss':>15}{'MARKET log-loss':>17}{'AUC':>7}{'n':>7}   verdict")
        for t in ['ATP', 'WTA']:
            h = md[t]['holdout_metrics']
            beats = h['log_loss_cal'] < h['log_loss_vegas']
            v = "beats market ✅" if beats else "accurate, market is sharper"
            print(f"   {t:<6}{h['log_loss_cal']:>15}{h['log_loss_vegas']:>17}{h['auc_cal']:>7}{h['holdout_n']:>7}   {v}")
    except Exception as e:
        print(f"   ⚠️ ATP/WTA metrics unavailable: {e}")

    # ── ITF-M / ITF-W: heavy-model holdout vs Elo-alone ──
    print("\n📊 ITF-M / ITF-W  (vs the Elo-alone baseline — no market line exists for ITF)")
    print(f"   {'tour':<8}{'model log-loss':>15}{'ELO log-loss':>14}{'AUC':>7}{'n':>8}   verdict")
    for t in ['itf-m', 'itf-w']:
        path = os.path.join('models', f'{t}_model_bundle.pkl')
        try:
            h = joblib.load(path)['holdout_metrics']
            beats = h['log_loss_model'] < h['log_loss_elo']
            v = "beats Elo ✅" if beats else "no gain over Elo"
            print(f"   {t.upper():<8}{h['log_loss_model']:>15}{h['log_loss_elo']:>14}{h['auc_model']:>7}{h['holdout_n']:>8}   {v}")
        except Exception as e:
            print(f"   ⚠️ {t.upper()} unavailable (run train_itf_models.py): {e}")

    # ── live calibration check (ATP/WTA model on the current OOS frame) ──
    try:
        import daily_backtest as db
        df, _ = db.prepare_backtest_frame(verbose=False)
        y = (df['Player_A_Won'].values == 1).astype(int)
        p = df['p_final_a'].values
        v = df['vegas_prob_a'].values   # Pinnacle-first closing prob
        print(f"\n🌡️  YOUR MODEL calibration on {len(df):,} held-out matches (does a predicted X% win X%?):")
        print(f"   {'model says':<14}{'predicted':>11}{'actually won':>14}{'n':>7}")
        for lo in [0.2, 0.4, 0.6, 0.8]:
            m = (p >= lo) & (p < lo + 0.2)
            if m.sum() > 30:
                print(f"   {f'{lo*100:.0f}-{lo*100+20:.0f}%':<14}{p[m].mean()*100:>10.0f}%{y[m].mean()*100:>13.0f}%{int(m.sum()):>7}")

        # ── how good is Pinnacle? its own calibration + how often it's "right" ──
        from sklearn.metrics import log_loss as _ll
        print(f"\n🎯 HOW GOOD IS PINNACLE? Its closing line on the same {len(df):,} matches:")
        print(f"   {'Pinnacle says':<14}{'predicted':>11}{'actually won':>14}{'n':>7}")
        for lo in np.arange(0.0, 1.0, 0.1):
            m = (v >= lo) & (v < lo + 0.1)
            if m.sum() > 25:
                print(f"   {f'{lo*100:.0f}-{lo*100+10:.0f}%':<14}{v[m].mean()*100:>10.0f}%{y[m].mean()*100:>13.0f}%{int(m.sum()):>7}")
        _gap = abs(v.mean() - y.mean()) * 100
        _fav_hit = ((v > 0.5) == (y == 1)).mean() * 100
        print(f"   overall: Pinnacle predicted {v.mean()*100:.1f}%, reality {y.mean()*100:.1f}% (gap {_gap:.1f}pp) | "
              f"log-loss {_ll(y, np.clip(v,1e-6,1-1e-6)):.4f} | favorite won {_fav_hit:.0f}% of the time")
        print(f"   coin-flip log-loss = 0.693. Pinnacle ≈0.58 = the sharpest public price; its calibration")
        print(f"   being near-perfect is exactly why we use it as the fair value (your edge = beating its PRICE,")
        print(f"   not its accuracy — Kalshi being cheaper than this calibrated number).")
    except Exception as e:
        print(f"   ⚠️ calibration check unavailable: {e}")

    print("\nℹ️  'Accurate' here = predicts winners well (backtestable). Whether that accuracy")
    print("   BEATS a given price (ATP/WTA vs Pinnacle: no; ITF vs Kalshi: unknown) is a")
    print("   separate question — the forward-test (divergence_tracker) answers the ITF one.")


if __name__ == "__main__":
    report()
