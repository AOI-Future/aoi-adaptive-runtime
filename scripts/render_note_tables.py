#!/usr/bin/env python3
"""Render note.com-ready editorial PNG comparison tables for the AAR M1 16GB article.

Uses headless Google Chrome with an isolated temporary user-data-dir so running browser
profiles are never touched, measures exact DOM height via --dump-dom, and captures crisp
2x Retina PNGs tightly cropped to the card + 32px canvas padding.
"""
# ruff: noqa: E501  # Embedded HTML table markup rows intentionally exceed 100 chars.

from __future__ import annotations

import argparse
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DEFAULT_OUTPUT_DIR = Path("docs/articles/assets/2026-11-26-note")
CANVAS_WIDTH = 1280
DEVICE_SCALE = 2

BASE_CSS = """
* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
}
html, body {
  width: 1280px;
  background: #F8FAFC;
  color: #0F172A;
  font-family: 'Hiragino Sans', 'Hiragino Kaku Gothic ProN', 'Yu Gothic',
               -apple-system, BlinkMacSystemFont, sans-serif;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}
.canvas {
  width: 1280px;
  padding: 32px;
  background: #F8FAFC;
}
.card {
  background: #FFFFFF;
  border: 1px solid #CBD5E1;
  border-radius: 16px;
  overflow: hidden;
  box-shadow: 0 6px 24px rgba(15, 23, 42, 0.06);
}
.accent-bar {
  height: 6px;
  background: linear-gradient(90deg, #1E3A8A 0%, #0EA5E9 100%);
}
.accent-bar.danger {
  background: linear-gradient(90deg, #991B1B 0%, #DC2626 55%, #F59E0B 100%);
}
.accent-bar.emerald {
  background: linear-gradient(90deg, #1E3A8A 0%, #0284C7 55%, #059669 100%);
}
.card-body {
  padding: 24px 28px 22px 28px;
}
.header-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 10px;
}
.eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-family: 'SF Mono', Menlo, monospace;
  font-size: 12.5px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: #1E3A8A;
  background: #EFF6FF;
  border: 1px solid #BFDBFE;
  border-radius: 999px;
  padding: 4px 12px;
}
.eyebrow.danger {
  color: #991B1B;
  background: #FEF2F2;
  border-color: #FECACA;
}
.eyebrow.emerald {
  color: #065F46;
  background: #ECFDF5;
  border-color: #A7F3D0;
}
.meta-pill {
  font-family: 'SF Mono', Menlo, monospace;
  font-size: 12.5px;
  font-weight: 600;
  color: #475569;
  background: #F1F5F9;
  border-radius: 999px;
  padding: 4px 12px;
}
h1.title {
  font-size: 23px;
  font-weight: 800;
  line-height: 1.32;
  color: #0F172A;
  letter-spacing: -0.01em;
}
.subtitle {
  margin-top: 6px;
  font-size: 14.5px;
  line-height: 1.5;
  color: #475569;
}
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px;
  margin-top: 16px;
}
.kpi-box {
  border-radius: 12px;
  padding: 12px 14px;
  border: 1px solid #E2E8F0;
  background: #F8FAFC;
}
.kpi-box.good {
  background: #F0FDF4;
  border-color: #BBF7D0;
}
.kpi-box.bad {
  background: #FEF2F2;
  border-color: #FECACA;
}
.kpi-box.blue {
  background: #F0F9FF;
  border-color: #BAE6FD;
}
.kpi-box.amber {
  background: #FFFBEB;
  border-color: #FDE68A;
}
.kpi-label {
  font-size: 12.5px;
  font-weight: 700;
  color: #475569;
  margin-bottom: 4px;
}
.kpi-value {
  font-family: 'SF Mono', Menlo, monospace;
  font-size: 21px;
  font-weight: 800;
  line-height: 1.2;
  color: #0F172A;
}
.kpi-box.good .kpi-value { color: #166534; }
.kpi-box.bad .kpi-value { color: #991B1B; }
.kpi-box.blue .kpi-value { color: #0369A1; }
.kpi-box.amber .kpi-value { color: #92400E; }
.kpi-sub {
  margin-top: 3px;
  font-size: 12.5px;
  color: #475569;
  line-height: 1.35;
}
.section-label {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-top: 18px;
  margin-bottom: 8px;
}
.section-badge {
  font-family: 'SF Mono', Menlo, monospace;
  font-size: 12px;
  font-weight: 800;
  color: #FFFFFF;
  background: #1E3A8A;
  border-radius: 6px;
  padding: 3px 8px;
  white-space: nowrap;
}
.section-badge.sky {
  background: #0284C7;
}
.section-title {
  font-size: 16.5px;
  font-weight: 800;
  color: #0F172A;
}
.table-wrap {
  margin-top: 16px;
  border: 1px solid #CBD5E1;
  border-radius: 12px;
  overflow: hidden;
}
.section-label + .table-wrap {
  margin-top: 0;
}
table {
  width: 100%;
  border-collapse: collapse;
  table-layout: fixed;
}
thead th {
  background: #1E3A8A;
  color: #FFFFFF;
  font-size: 14px;
  font-weight: 700;
  line-height: 1.35;
  padding: 11px 10px;
  text-align: left;
  vertical-align: middle;
  border-right: 1px solid rgba(255, 255, 255, 0.14);
}
thead th:last-child {
  border-right: none;
}
thead th.num {
  text-align: right;
}
thead th.center {
  text-align: center;
}
thead th.col-win {
  background: #0369A1;
}
thead th.col-best {
  background: #166534;
}
thead th.col-danger {
  background: #991B1B;
}
.th-tag {
  display: inline-block;
  margin-top: 4px;
  font-size: 11px;
  font-weight: 800;
  padding: 2px 7px;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.22);
  color: #FFFFFF;
  letter-spacing: 0.02em;
}
.th-sub {
  display: block;
  margin-top: 2px;
  font-family: 'SF Mono', Menlo, monospace;
  font-size: 11.5px;
  font-weight: 500;
  color: rgba(255, 255, 255, 0.85);
}
tbody tr {
  border-top: 1px solid #E2E8F0;
}
tbody tr:nth-child(even) {
  background: #F8FAFC;
}
tbody tr:nth-child(odd) {
  background: #FFFFFF;
}
tbody tr.row-highlight {
  background: #F0FDF4;
}
tbody tr.row-danger {
  background: #FEF2F2;
}
tbody tr.row-total {
  background: #EFF6FF;
  border-top: 2px solid #1E3A8A;
}
tbody td {
  padding: 10px 10px;
  font-size: 15px;
  line-height: 1.4;
  vertical-align: middle;
  color: #0F172A;
  border-right: 1px solid #E2E8F0;
  word-break: keep-all;
  overflow-wrap: break-word;
}
tbody td:last-child {
  border-right: none;
}
tbody td.metric {
  font-weight: 700;
  color: #0F172A;
  font-size: 14.5px;
}
tbody td.num {
  text-align: right;
  font-family: 'SF Mono', Menlo, monospace;
  font-variant-numeric: tabular-nums;
}
tbody td.center {
  text-align: center;
}
tbody td.win {
  background: #DCFCE7;
  color: #166534;
  font-weight: 800;
}
tbody td.soft-win {
  background: #F0FDF4;
  color: #166534;
}
tbody td.fail {
  background: #FEE2E2;
  color: #991B1B;
  font-weight: 800;
}
tbody td.soft-fail {
  background: #FEF2F2;
  color: #991B1B;
}
tbody td.warn {
  background: #FEF3C7;
  color: #92400E;
  font-weight: 700;
}
tbody td.boost {
  background: #E0F2FE;
  color: #0369A1;
  font-weight: 800;
}
.val {
  display: block;
  font-weight: 700;
  font-size: 15.5px;
  line-height: 1.3;
}
.val-plain {
  display: block;
  font-weight: 500;
  font-size: 15px;
  line-height: 1.3;
}
.sub {
  display: block;
  margin-top: 2px;
  font-size: 12.5px;
  font-weight: 500;
  color: #475569;
  line-height: 1.3;
}
td.win .sub, td.soft-win .sub { color: #166534; opacity: 0.9; }
td.fail .sub, td.soft-fail .sub { color: #991B1B; opacity: 0.9; }
td.warn .sub { color: #92400E; opacity: 0.9; }
td.boost .sub { color: #0369A1; opacity: 0.9; }
.code {
  font-family: 'SF Mono', Menlo, monospace;
  font-size: 13px;
  font-weight: 600;
  background: #F1F5F9;
  color: #0F172A;
  padding: 1px 5px;
  border-radius: 4px;
}
.pill {
  display: inline-block;
  font-size: 13px;
  font-weight: 800;
  line-height: 1.2;
  padding: 4px 10px;
  border-radius: 999px;
  white-space: nowrap;
}
.pill.pass {
  background: #DCFCE7;
  color: #166534;
  border: 1px solid #86EFAC;
}
.pill.fail {
  background: #FEE2E2;
  color: #991B1B;
  border: 1px solid #FCA5A5;
}
.pill.warn {
  background: #FEF3C7;
  color: #92400E;
  border: 1px solid #FCD34D;
}
.pill.info {
  background: #E0F2FE;
  color: #0369A1;
  border: 1px solid #7DD3FC;
}
.footer {
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid #E2E8F0;
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 16px;
  font-size: 12.5px;
  line-height: 1.5;
  color: #64748B;
}
.footnotes {
  flex: 1;
}
.footnotes p {
  margin-bottom: 2px;
}
.footnotes p:last-child {
  margin-bottom: 0;
}
.source {
  font-family: 'SF Mono', Menlo, monospace;
  font-size: 12px;
  font-weight: 600;
  color: #64748B;
  white-space: nowrap;
}
"""

HEIGHT_SCRIPT = """
<script>
window.addEventListener('load', () => {
  const canvas = document.querySelector('.canvas');
  const h = Math.ceil(canvas.getBoundingClientRect().height);
  const meta = document.createElement('meta');
  meta.setAttribute('name', 'render-height');
  meta.setAttribute('content', String(h));
  document.head.appendChild(meta);
});
</script>
"""


@dataclass(frozen=True)
class FigureSpec:
    filename: str
    html_body: str


def wrap_html(body: str) -> str:
    return (
        "<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>"
        f"<style>{BASE_CSS}</style>{HEIGHT_SCRIPT}</head>"
        f"<body><div class='canvas'>{body}</div></body></html>"
    )


def build_fig01() -> FigureSpec:
    body = """
<div class="card">
  <div class="accent-bar"></div>
  <div class="card-body">
    <div class="header-top">
      <span class="eyebrow">FIG 01 · PHASE 1 BENCHMARK</span>
      <span class="meta-pill">Mac mini M1 16GB (68 GB/s) · Qwen3.5-4B 4-bit · 14タスク</span>
    </div>
    <h1 class="title">Phase 1：Qwen3.5-4B 4ランタイム＋補足対照 実測比較</h1>
    <p class="subtitle">
      日常常駐アプリ稼働のまま（enable_thinking=false / temperature=0.0）、C1（単発×2）＋C2（4K/8K 2並列）を自動採点・macmon 同時計測
    </p>

    <div class="table-wrap">
      <table>
        <colgroup>
          <col style="width: 19.5%;">
          <col style="width: 13.5%;">
          <col style="width: 14%;">
          <col style="width: 13%;">
          <col style="width: 14.5%;">
          <col style="width: 12.75%;">
          <col style="width: 12.75%;">
        </colgroup>
        <thead>
          <tr>
            <th>指標</th>
            <th class="num col-win">Kapitsa ANE ON<span class="th-sub">--dflash auto</span><span class="th-tag">C1 最速・最少J</span></th>
            <th class="num col-best">Kapitsa ANE ON<span class="th-sub">--dflash none</span><span class="th-tag">日常16GB最適</span></th>
            <th class="num">Kapitsa ANE OFF<span class="th-sub">NI_ANE=0</span></th>
            <th class="num">MLX-LM 0.32.2<span class="th-sub">デフォルト設定</span></th>
            <th class="num">llama.cpp<span class="th-sub">-c 8192 -np 2</span></th>
            <th class="num">llama.cpp<span class="th-sub">-c 16384 -np 2</span></th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="metric">C1 4K Prefill<span class="sub">tok/s (TTFT)</span></td>
            <td class="num win"><span class="val">492.4</span><span class="sub">7.57秒</span></td>
            <td class="num soft-win"><span class="val">410.4</span><span class="sub">9.09秒</span></td>
            <td class="num"><span class="val-plain">230.2</span><span class="sub">16.19秒</span></td>
            <td class="num"><span class="val-plain">177.3</span><span class="sub">20.99秒</span></td>
            <td class="num"><span class="val-plain">197.0</span><span class="sub">18.90秒</span></td>
            <td class="num"><span class="val-plain">190.8</span><span class="sub">19.5秒</span></td>
          </tr>
          <tr>
            <td class="metric">C1 8K Prefill<span class="sub">tok/s (TTFT)</span></td>
            <td class="num win"><span class="val">460.5</span><span class="sub">15.09秒</span></td>
            <td class="num soft-win"><span class="val">357.7</span><span class="sub">19.44秒</span></td>
            <td class="num"><span class="val-plain">223.7</span><span class="sub">31.06秒</span></td>
            <td class="num"><span class="val-plain">175.9</span><span class="sub">39.47秒</span></td>
            <td class="num warn"><span class="val">N/A</span><span class="sub">4096/slot エラー</span></td>
            <td class="num"><span class="val-plain">181.7</span><span class="sub">38.2秒</span></td>
          </tr>
          <tr>
            <td class="metric">C1 純粋 Decode<span class="sub">平均 tok/s (範囲)</span></td>
            <td class="num soft-win"><span class="val">38.6</span><span class="sub">28–51</span></td>
            <td class="num win"><span class="val">39.7</span><span class="sub">21–60</span></td>
            <td class="num"><span class="val-plain">38.9</span><span class="sub">28–51</span></td>
            <td class="num"><span class="val-plain">18.3</span><span class="sub">17–19</span></td>
            <td class="num"><span class="val-plain">16.7</span><span class="sub">16–17</span></td>
            <td class="num"><span class="val-plain">15.0</span></td>
          </tr>
          <tr>
            <td class="metric">C2-4K / C2-8K Decode<span class="sub">並列時 tok/s</span></td>
            <td class="num"><span class="val-plain">10.2 / 10.2</span></td>
            <td class="num win"><span class="val">29.9 / 25.4</span><span class="sub">2.5〜2.9倍逆転</span></td>
            <td class="num"><span class="val-plain">8.7 / 8.8</span></td>
            <td class="num"><span class="val-plain">15.4 / 15.3</span></td>
            <td class="num warn"><span class="val">9.3 / 失敗</span></td>
            <td class="num"><span class="val-plain">8.7 / 7.5</span></td>
          </tr>
          <tr>
            <td class="metric">C1 / C2 スループット<span class="sub">成功タスク / 時</span></td>
            <td class="num win"><span class="val">239.0 / 226.5</span></td>
            <td class="num win"><span class="val">192.9 / 236.3</span><span class="sub">C2 全体トップ</span></td>
            <td class="num"><span class="val-plain">171.0 / 126.2</span></td>
            <td class="num"><span class="val-plain">133.4 / 94.0</span></td>
            <td class="num"><span class="val-plain">169.7 / 130.8</span></td>
            <td class="num"><span class="val-plain">125.2 / 95.8</span></td>
          </tr>
          <tr>
            <td class="metric">Peak <span class="code">ri_phys_footprint</span><span class="sub">基準: &lt;= 6.0 GiB</span></td>
            <td class="num"><span class="val-plain">4.82 GiB</span></td>
            <td class="num soft-win"><span class="val">4.14 GiB</span></td>
            <td class="num"><span class="val-plain">4.70 GiB</span></td>
            <td class="num fail"><span class="val">7.84 GiB ❌</span><span class="sub">6 GiB 超過</span></td>
            <td class="num soft-win"><span class="val">3.27 GiB</span></td>
            <td class="num soft-win"><span class="val">3.63 GiB</span></td>
          </tr>
          <tr>
            <td class="metric">ホスト Swap 増分 (Δ)<span class="sub">基準: 持続増加なし</span></td>
            <td class="num"><span class="val-plain">-186.9 MiB</span></td>
            <td class="num win"><span class="val">-886.4 MiB</span></td>
            <td class="num"><span class="val-plain">-208.0 MiB</span></td>
            <td class="num fail"><span class="val" style="white-space:nowrap;">+2,181.6 MiB ❌</span><span class="sub">持続スワップ急増</span></td>
            <td class="num"><span class="val-plain">-198.6 MiB</span></td>
            <td class="num warn"><span class="val">+1,388.3 MiB</span></td>
          </tr>
          <tr>
            <td class="metric">SSD 書込量 (<span class="code">disk_write</span>)<span class="sub">スラッシング監視</span></td>
            <td class="num win"><span class="val">185.4 MB</span></td>
            <td class="num soft-win"><span class="val">249.6 MB</span></td>
            <td class="num"><span class="val-plain">910.9 MB</span></td>
            <td class="num fail"><span class="val">4,903.3 MB ❌</span><span class="sub">4.9 GB 書込</span></td>
            <td class="num"><span class="val-plain">989.9 MB</span></td>
            <td class="num warn"><span class="val">3,508.8 MB</span></td>
          </tr>
          <tr>
            <td class="metric">ANE 電力<span class="sub">C1 平均 / ピーク</span></td>
            <td class="num boost"><span class="val">2.79 W</span><span class="sub">ピーク 7.91 W</span></td>
            <td class="num boost"><span class="val">2.20 W</span><span class="sub">ピーク 7.81 W</span></td>
            <td class="num"><span class="val-plain">0.00 W</span></td>
            <td class="num"><span class="val-plain">0.00 W</span></td>
            <td class="num"><span class="val-plain">0.00 W</span></td>
            <td class="num"><span class="val-plain">0.00 W</span></td>
          </tr>
          <tr>
            <td class="metric">全体消費電力量<span class="sub">System J / 成功タスク</span></td>
            <td class="num win"><span class="val">405.3 J/task</span><span class="sub">MLX比 -47.0%</span></td>
            <td class="num soft-win"><span class="val">486.7 J/task</span></td>
            <td class="num"><span class="val-plain">594.0 J/task</span></td>
            <td class="num"><span class="val-plain">764.4 J/task</span></td>
            <td class="num"><span class="val-plain">636.4 J/task</span><span class="sub">4K迄</span></td>
            <td class="num warn"><span class="val">978.4 J/task</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="footer">
      <div class="footnotes">
        <p>※ 全条件で長文タスク（4K/8K）先頭へ固有 ID を挿入し KV プリフィルスキップを防止した純粋コールド計測。</p>
      </div>
      <div class="source">AOI Adaptive Runtime (AAR) · Phase 1 Telemetry</div>
    </div>
  </div>
</div>
"""
    return FigureSpec("fig01_phase1_4way_benchmark.png", body)


def build_fig02() -> FigureSpec:
    body = """
<div class="card">
  <div class="accent-bar danger"></div>
  <div class="card-body">
    <div class="header-top">
      <span class="eyebrow danger">FIG 02 · PHASE 1.5 PHYSICAL LIMIT (NO-GO)</span>
      <span class="meta-pill">Mac mini M1 16GB · Option A Go/No-Go ゲート検証</span>
    </div>
    <h1 class="title">Phase 1.5：Inkling-2-Mini 2-bit (7.90 GiB) vs Qwen3.5-4B — M1 16GB の物理限界</h1>
    <p class="subtitle">
      26.4B MoE モデルは知能面で 4B に圧勝した一方、日常常駐アプリ稼働の 16GB RAM 上では全 9 ゲートで物理破綻し正式却下（ADR-001）
    </p>

    <div class="kpi-strip">
      <div class="kpi-box bad">
        <div class="kpi-label">SSD スワップ書込</div>
        <div class="kpi-value">83.99 GB</div>
        <div class="kpi-sub">基準 1.5 GB の 54.7 倍超過</div>
      </div>
      <div class="kpi-box bad">
        <div class="kpi-label">メモリ圧迫ピーク / Swap</div>
        <div class="kpi-value">99.0% / 16 GiB</div>
        <div class="kpi-sub">GPU 9.52〜10.09 GiB 占有</div>
      </div>
      <div class="kpi-box bad">
        <div class="kpi-label">電力プロファイル逆転</div>
        <div class="kpi-value">CPU 10.8 W</div>
        <div class="kpi-sub">GPU 2.5 W（メモリ待ち飢餓）</div>
      </div>
      <div class="kpi-box bad">
        <div class="kpi-label">難問 5 問合計時間</div>
        <div class="kpi-value">25 分 40 秒</div>
        <div class="kpi-sub">4B 比 32.9 倍低速 · 60 倍電力量</div>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <colgroup>
          <col style="width: 24%;">
          <col style="width: 14%;">
          <col style="width: 28%;">
          <col style="width: 24%;">
          <col style="width: 10%;">
        </colgroup>
        <thead>
          <tr>
            <th>Phase 1.5 Go/No-Go ゲート</th>
            <th>必達基準</th>
            <th class="col-danger">Inkling-2-Mini 実測<span class="th-sub">UD-IQ2_XXS (2-bit / 7.90 GiB)</span></th>
            <th class="col-best">比較：Qwen3.5-4B<span class="th-sub">Kapitsa ANE ON (--dflash none)</span></th>
            <th class="center">判定</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="metric">GPU メモリ使用量<span class="sub"><span class="code">gpu_mem_in_use</span></span></td>
            <td>安全圏内</td>
            <td class="soft-fail"><span class="val">9.52〜10.09 GiB</span><span class="sub">-lm none 実体 8.70 GiB</span></td>
            <td class="soft-win"><span class="val">3.59 GiB</span><span class="sub">ri_phys_footprint 3.35–4.14 GiB</span></td>
            <td class="center"><span class="pill fail">❌ FAIL</span></td>
          </tr>
          <tr>
            <td class="metric">メモリ圧迫率<span class="sub">平均 / ピーク</span></td>
            <td><span class="code">&lt; 80%</span></td>
            <td class="fail"><span class="val">89.3% / 99.0%</span></td>
            <td class="soft-win"><span class="val">52.0% / 55.0%</span></td>
            <td class="center"><span class="pill fail">❌ FAIL</span></td>
          </tr>
          <tr>
            <td class="metric">ホストスワップ最大値</td>
            <td>収束・増分小</td>
            <td class="fail"><span class="val">15.96 GiB（約 16 GiB）</span></td>
            <td class="soft-win"><span class="val">実行中 -2,420 MiB</span><span class="sub">純減</span></td>
            <td class="center"><span class="pill fail">❌ FAIL</span></td>
          </tr>
          <tr>
            <td class="metric">SSD 書込量<span class="sub"><span class="code">disk_write</span></span></td>
            <td><span class="code">&lt; 1.5 GB / run</span></td>
            <td class="fail"><span class="val">83,988.0 MB (83.99 GB)</span><span class="sub">54.7 倍超過</span></td>
            <td class="soft-win"><span class="val">1.03 GB</span><span class="sub">Office 単体 250 MB</span></td>
            <td class="center"><span class="pill fail">❌ FAIL</span></td>
          </tr>
          <tr>
            <td class="metric">CPU / GPU 平均電力</td>
            <td>GPU 主導</td>
            <td class="soft-fail"><span class="val">CPU 10.13〜10.79 W</span><span class="sub">ピーク 16.9 W / GPU 2.47〜2.68 W</span></td>
            <td class="soft-win"><span class="val">GPU 8.26 W / CPU 1.05 W</span><span class="sub">ANE 1.16–2.79 W</span></td>
            <td class="center"><span class="pill fail">❌ FAIL</span></td>
          </tr>
          <tr>
            <td class="metric">純粋 Decode 速度</td>
            <td><span class="code">&gt;= 12.0 tok/s</span></td>
            <td class="soft-fail"><span class="val">5.41〜5.47 tok/s</span><span class="sub">範囲 4.65–6.28</span></td>
            <td class="soft-win"><span class="val">39.7〜51.7 tok/s</span></td>
            <td class="center"><span class="pill fail">❌ FAIL</span></td>
          </tr>
          <tr>
            <td class="metric">4K / 8K プリフィル時間</td>
            <td>実用圏内</td>
            <td class="soft-fail"><span class="val">4K 178.9 秒 / 8K 460.0 秒</span><span class="sub">8K は 7 分 40 秒</span></td>
            <td class="soft-win"><span class="val">4K 9.1 秒 / 8K 19.4 秒</span></td>
            <td class="center"><span class="pill fail">❌ FAIL</span></td>
          </tr>
          <tr>
            <td class="metric">難問 5 問合計時間</td>
            <td>対話可能</td>
            <td class="fail"><span class="val">25 分 40 秒（1,539.5 秒）</span></td>
            <td class="soft-win"><span class="val">46.8 秒</span><span class="sub">32.9 倍高速</span></td>
            <td class="center"><span class="pill fail">❌ FAIL</span></td>
          </tr>
          <tr>
            <td class="metric">System 消費電力量<span class="sub">J / 成功タスク</span></td>
            <td>低電力</td>
            <td class="fail"><span class="val">23,527.5 J/task</span><span class="sub">4B 比 約 60 倍</span></td>
            <td class="soft-win"><span class="val">392.6〜1,164.2 J/task</span></td>
            <td class="center"><span class="pill fail">❌ FAIL</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="footer">
      <div class="footnotes">
        <p>※ 隔離版 llama.cpp (b12751) にて計測。匿名割当 (-lm none) 対照でも 200 秒で 23.98 GB の破壊的書込を確認し、Option C へ転換。</p>
      </div>
      <div class="source">AOI Adaptive Runtime (AAR) · Phase 1.5 Go/No-Go</div>
    </div>
  </div>
</div>
"""
    return FigureSpec("fig02_phase15_inkling_physical_wall.png", body)


def build_fig03() -> FigureSpec:
    body = """
<div class="card">
  <div class="accent-bar emerald"></div>
  <div class="card-body">
    <div class="header-top">
      <span class="eyebrow emerald">FIG 03 · PHASE 3 LIVE SOAK TEST</span>
      <span class="meta-pill">Hermes Agent v0.23.4 → AAR Gateway → Kapitsa ANE ON (64K)</span>
    </div>
    <h1 class="title">Phase 3：実エージェント（Hermes）4 ステージ 180 秒連続ソーク試験結果</h1>
    <p class="subtitle">
      プローブ・実ファイルツール・3 ターン継続・C2/C3 同時バースト・10 連混合ソークの計 30 リクエストを macmon 360 サンプルで完全監視
    </p>

    <div class="kpi-strip">
      <div class="kpi-box good">
        <div class="kpi-label">HTTP 成功率 / タイムアウト</div>
        <div class="kpi-value">30 / 30</div>
        <div class="kpi-sub">HTTP 200 100%・エラー 0</div>
      </div>
      <div class="kpi-box good">
        <div class="kpi-label">Peak 物理メモリ (64K有効)</div>
        <div class="kpi-value">3.91 GiB</div>
        <div class="kpi-sub">上限 6.0 GiB に対し余裕 2.09 GiB</div>
      </div>
      <div class="kpi-box blue">
        <div class="kpi-label">メモリ圧迫ピーク</div>
        <div class="kpi-value">78.0%</div>
        <div class="kpi-sub">平均 72.1%（警戒線 &lt;80% 内）</div>
      </div>
      <div class="kpi-box good">
        <div class="kpi-label">総 SSD 書込量</div>
        <div class="kpi-value">805.4 MB</div>
        <div class="kpi-sub">基準 &lt;1.5 GB（Stage 4 は 135.4 MB）</div>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <colgroup>
          <col style="width: 26%;">
          <col style="width: 44%;">
          <col style="width: 20%;">
          <col style="width: 10%;">
        </colgroup>
        <thead>
          <tr>
            <th>項目</th>
            <th>Phase 3 実測結果（180 秒連続ソーク）</th>
            <th>ガードレール基準</th>
            <th class="center">判定</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="metric">HTTP 成功率 / タイムアウト</td>
            <td class="soft-win"><span class="val">30 / 30（HTTP 200・エラー 0・タイムアウト 0）</span></td>
            <td>失敗 0</td>
            <td class="center"><span class="pill pass">✅ PASS</span></td>
          </tr>
          <tr>
            <td class="metric">ベンチマーク検証合格率</td>
            <td><span class="val">23 / 24（95.8%）</span><span class="sub">唯一不合格は多モード search_files 引数境界</span></td>
            <td>高信頼</td>
            <td class="center"><span class="pill pass">✅ PASS</span></td>
          </tr>
          <tr>
            <td class="metric">Kapitsa Peak <span class="code">ri_phys_footprint</span></td>
            <td class="soft-win"><span class="val">3.91 GiB（4,002.5 MiB）</span><span class="sub">平均 3.87 GiB</span></td>
            <td><span class="code">&lt;= 6.0 GiB</span><span class="sub">余裕 2.09 GiB</span></td>
            <td class="center"><span class="pill pass">✅ PASS</span></td>
          </tr>
          <tr>
            <td class="metric">Peak <span class="code">gpu_mem_in_use</span></td>
            <td><span class="val">4.23 GiB（4,331.3 MiB）</span></td>
            <td>安全圏内</td>
            <td class="center"><span class="pill pass">✅ PASS</span></td>
          </tr>
          <tr>
            <td class="metric">メモリ圧迫率 (平均 / ピーク)</td>
            <td><span class="val">72.1% / 78.0%</span></td>
            <td><span class="code">&lt; 80%</span></td>
            <td class="center"><span class="pill pass">✅ PASS</span></td>
          </tr>
          <tr>
            <td class="metric">ホスト Swap 増分</td>
            <td>
              <span class="val">C2 バースト -16.0 / C3 +0.0 / Stage 4 -73.3 MiB</span>
              <span class="sub">全体 +220 MiB（初回立上げ分を含む・以後持続増加なし）</span>
            </td>
            <td>持続増加なし</td>
            <td class="center"><span class="pill pass">✅ PASS</span></td>
          </tr>
          <tr>
            <td class="metric">SSD 書込量 (<span class="code">disk_write</span>)</td>
            <td class="soft-win"><span class="val">全体 805.4 MB</span><span class="sub">Stage 4 単体 135.4 MB</span></td>
            <td><span class="code">&lt; 1.5 GB</span></td>
            <td class="center"><span class="pill pass">✅ PASS</span></td>
          </tr>
          <tr>
            <td class="metric">電力 / エネルギー効率</td>
            <td>
              <span class="val">207.9 J/req (Sys) · 113.4 J/req (Chip)</span>
              <span class="sub">Chip 14.49 W / ANE 2.96 W（ピーク 7.99 W）</span>
            </td>
            <td>省電力</td>
            <td class="center"><span class="pill pass">✅ PASS</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="footer">
      <div class="footnotes">
        <p>※ max_concurrency=1 優先度キュー＋ToolCallCoercer ライブ補正（coerced_fields_total: 0 → 1）を実機確認。</p>
      </div>
      <div class="source">AOI Adaptive Runtime (AAR) · Phase 3 Hermes Soak</div>
    </div>
  </div>
</div>
"""
    return FigureSpec("fig03_phase3_hermes_soak.png", body)


def build_fig04() -> FigureSpec:
    body = """
<div class="card">
  <div class="accent-bar"></div>
  <div class="card-body">
    <div class="header-top">
      <span class="eyebrow">FIG 04 · PHASE 3 CONTEXT &amp; KV CACHE MECHANICS</span>
      <span class="meta-pill">Qwen3.5-4B (GDN KV: 36 KB/tok) · Kapitsa 単一スロット KV</span>
    </div>
    <h1 class="title">Phase 3 実践知見：64K コンテキスト「初期増 0 MiB」とウォーム KV「136 倍高速化」</h1>
    <p class="subtitle">
      実エージェントの体感速度を決めたのはデコード速度ではなく、64K 枠の遅延割当・ツール数の絞り込み・単一スロット KV プレフィックス維持だった
    </p>

    <div class="section-label">
      <span class="section-badge">PANEL A</span>
      <span class="section-title">Kapitsa --context 比較：64K（65,536）にしても初期メモリ増加 0 MiB</span>
    </div>
    <div class="table-wrap">
      <table>
        <colgroup>
          <col style="width: 21%;">
          <col style="width: 13%;">
          <col style="width: 24%;">
          <col style="width: 22%;">
          <col style="width: 20%;">
        </colgroup>
        <thead>
          <tr>
            <th>Kapitsa<span class="th-sub">--context</span></th>
            <th class="num">起動時間</th>
            <th class="num">ロード後 RSS<span class="th-sub">ri_phys_footprint</span></th>
            <th class="center">Hermes 19 ツール<span class="th-sub">11,303 tok</span></th>
            <th class="center">Hermes 64K 下限<span class="th-sub">MINIMUM_CONTEXT_LENGTH</span></th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="metric"><span class="code">8192</span></td>
            <td class="num"><span class="val-plain">9.23 秒</span></td>
            <td class="num"><span class="val-plain">3,323.5 MiB (3.25 GiB)</span></td>
            <td class="center"><span class="pill fail">❌ 拒否</span></td>
            <td class="center"><span class="pill fail">❌ 不適合</span></td>
          </tr>
          <tr>
            <td class="metric"><span class="code">16384</span></td>
            <td class="num"><span class="val-plain">8.70 秒</span></td>
            <td class="num"><span class="val-plain">3,323.7 MiB (3.25 GiB)</span></td>
            <td class="center"><span class="pill pass">✅ 処理可</span></td>
            <td class="center"><span class="pill fail">❌ 拒否</span></td>
          </tr>
          <tr class="row-highlight">
            <td class="metric win"><span class="val">65536（採用）</span></td>
            <td class="num win"><span class="val">9.56 秒</span></td>
            <td class="num win"><span class="val">3,322.7 MiB (3.24 GiB)</span><span class="sub">8K 比 初期増 0 MiB</span></td>
            <td class="center win"><span class="pill pass">✅ 処理可（最大 3.91 GiB）</span></td>
            <td class="center win"><span class="pill pass">✅ ネイティブ適合</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="section-label">
      <span class="section-badge sky">PANEL B</span>
      <span class="section-title">ツールセット絞り込み × ウォーム KV キャッシュ：30.5 秒 → 76.2 ms（約 136 倍）</span>
    </div>
    <div class="table-wrap">
      <table>
        <colgroup>
          <col style="width: 28%;">
          <col style="width: 11%;">
          <col style="width: 17%;">
          <col style="width: 26%;">
          <col style="width: 18%;">
        </colgroup>
        <thead>
          <tr>
            <th>ツールセット設定</th>
            <th class="num">ツール数</th>
            <th class="num">実 Prompt Tokens</th>
            <th class="num">TTFT</th>
            <th class="num">Hermes CLI 往復全体</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="metric">デフォルト（<span class="code">-t</span> なし）</td>
            <td class="num"><span class="val-plain">19</span></td>
            <td class="num soft-fail"><span class="val">11,303 tok</span></td>
            <td class="num soft-fail"><span class="val">30.5 秒</span><span class="sub">30,520.5 ms</span></td>
            <td class="num soft-fail"><span class="val">32.6 秒</span></td>
          </tr>
          <tr>
            <td class="metric"><span class="code">-t terminal,file</span></td>
            <td class="num"><span class="val-plain">8</span></td>
            <td class="num"><span class="val">5,619 tok</span></td>
            <td class="num"><span class="val">13.3 秒</span><span class="sub">13,333.3 ms</span></td>
            <td class="num"><span class="val">14.9 秒</span></td>
          </tr>
          <tr>
            <td class="metric"><span class="code">-t file</span>（コールド）</td>
            <td class="num"><span class="val-plain">4</span></td>
            <td class="num"><span class="val">4,316 tok</span></td>
            <td class="num"><span class="val">10.4 秒</span><span class="sub">10,362.4 ms</span></td>
            <td class="num"><span class="val">11.8 秒</span></td>
          </tr>
          <tr class="row-highlight">
            <td class="metric win"><span class="val">-t file（ウォーム KV ヒット）</span></td>
            <td class="num win"><span class="val">4</span></td>
            <td class="num win"><span class="val">4,316 tok</span></td>
            <td class="num win"><span class="val">76.2 ms</span><span class="sub">コールド比 約 136 倍高速化！</span></td>
            <td class="num win"><span class="val">1.41 秒</span><span class="sub">19 ツール比 23 倍短縮</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="footer">
      <div class="footnotes">
        <p>※ --idle-unload 10 併用時、10 分無通信で 3.24 GiB を OS へ返却し待機メモリ約 13 MB、次回復帰は約 9.5 秒。</p>
      </div>
      <div class="source">AOI Adaptive Runtime (AAR) · Phase 3 Context &amp; KV</div>
    </div>
  </div>
</div>
"""
    return FigureSpec("fig04_phase3_hermes_context_and_kv.png", body)


def build_fig05() -> FigureSpec:
    body = """
<div class="card">
  <div class="accent-bar emerald"></div>
  <div class="card-body">
    <div class="header-top">
      <span class="eyebrow emerald">FIG 05 · PHASE 4 PRODUCTION SHADOW EVAL</span>
      <span class="meta-pill">7 カテゴリ 30 ケース連続投入（144.0 秒）· macmon 288 サンプル</span>
    </div>
    <h1 class="title">Phase 4：本番エージェント（Hermes）30 ケース実処理シャドウ評価 ＆ 切替判定マトリクス</h1>
    <p class="subtitle">
      日常補助タスク（Wave 1）は 0.9〜8.9 秒・スワップ増ゼロで即戦力化できる一方、7.5K〜10K 重負荷（Cat 7）で明確な NO-GO 境界が露呈
    </p>

    <div class="kpi-strip">
      <div class="kpi-box good">
        <div class="kpi-label">自動採点 合格率</div>
        <div class="kpi-value">28 / 30 (93.3%)</div>
        <div class="kpi-sub">HTTP 200 100%（平均 4.82 秒/件）</div>
      </div>
      <div class="kpi-box good">
        <div class="kpi-label">Peak メモリ / 圧迫率</div>
        <div class="kpi-value">3.92 GiB / 77.0%</div>
        <div class="kpi-sub">80% 警戒線未満を維持</div>
      </div>
      <div class="kpi-box blue">
        <div class="kpi-label">消費エネルギー</div>
        <div class="kpi-value">64.3 J / req</div>
        <div class="kpi-sub">Chip 64.3 J / System 120.7 J</div>
      </div>
      <div class="kpi-box bad">
        <div class="kpi-label">Cat 7 の SSD 書込集中</div>
        <div class="kpi-value">40.5% (487 MB)</div>
        <div class="kpi-sub">わずか 2 件で総書込の 4 割消費</div>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <colgroup>
          <col style="width: 4%;">
          <col style="width: 23.5%;">
          <col style="width: 11.5%;">
          <col style="width: 10%;">
          <col style="width: 8.5%;">
          <col style="width: 12.5%;">
          <col style="width: 13.5%;">
          <col style="width: 16.5%;">
        </colgroup>
        <thead>
          <tr>
            <th class="center">#</th>
            <th>カテゴリ</th>
            <th class="num">合格率</th>
            <th class="num">平均 tok<span class="th-sub">in / out</span></th>
            <th class="num">平均 TTFT</th>
            <th class="num">Wall<span class="th-sub">平均 / 中央</span></th>
            <th class="num">SSD 書込<span class="th-sub">Swap Δ</span></th>
            <th class="center">判定（切替波）</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="center metric">1</td>
            <td class="metric"><span class="code">title_generation</span><span class="sub">997 件 / 30 日</span></td>
            <td class="num"><span class="val" style="white-space:nowrap;">4/5 (80%)</span><span class="sub">*1 厳格JSON 5/5</span></td>
            <td class="num"><span class="val-plain">291 / 18</span></td>
            <td class="num"><span class="val-plain">1.03 秒</span></td>
            <td class="num"><span class="val">2.00 秒</span><span class="sub">中央 1.34 秒</span></td>
            <td class="num"><span class="val-plain">280.6 MB</span><span class="sub">+223 MiB *2</span></td>
            <td class="center"><span class="pill pass">✅ Wave 1 即時 GO</span></td>
          </tr>
          <tr>
            <td class="center metric">2</td>
            <td class="metric"><span class="code">memory_query_rewrite</span><span class="sub">破損中（即時修復）</span></td>
            <td class="num soft-win"><span class="val" style="white-space:nowrap;">5/5 (100%)</span></td>
            <td class="num"><span class="val-plain">196 / 17</span></td>
            <td class="num soft-win"><span class="val">0.43 秒</span></td>
            <td class="num soft-win"><span class="val">0.90 秒</span><span class="sub">中央 0.71 秒</span></td>
            <td class="num soft-win"><span class="val">27.5 MB</span><span class="sub">+0.0 MiB</span></td>
            <td class="center"><span class="pill pass">✅ Wave 1 即時 GO</span></td>
          </tr>
          <tr>
            <td class="center metric">3</td>
            <td class="metric"><span class="code">post_ai_radar_json</span><span class="sub">402 件 / 30 日</span></td>
            <td class="num soft-win"><span class="val" style="white-space:nowrap;">5/5 (100%)</span></td>
            <td class="num"><span class="val-plain">612 / 73</span></td>
            <td class="num"><span class="val-plain">2.16 秒</span></td>
            <td class="num"><span class="val-plain">3.75 秒</span><span class="sub">中央 3.79 秒</span></td>
            <td class="num soft-win"><span class="val">95.9 MB</span><span class="sub">-24.0 MiB</span></td>
            <td class="center"><span class="pill warn">🟡 Wave 2 条件付</span></td>
          </tr>
          <tr>
            <td class="center metric">4</td>
            <td class="metric"><span class="code">monitor</span>(2) + <span class="code">tts_audio_tags</span>(2)</td>
            <td class="num"><span class="val" style="white-space:nowrap;">3/4 (75%)</span></td>
            <td class="num"><span class="val-plain">307 / 78</span></td>
            <td class="num"><span class="val-plain">1.13 秒</span></td>
            <td class="num"><span class="val-plain">2.62 秒</span><span class="sub">中央 2.71 秒</span></td>
            <td class="num"><span class="val-plain">82.2 MB</span><span class="sub">+0.0 MiB</span></td>
            <td class="center">
              <span class="pill pass" style="font-size:12px;padding:3px 8px;">monitor: Wave 1</span>
              <div style="height:4px;"></div>
              <span class="pill warn" style="font-size:12px;padding:3px 8px;">tts: 保留</span>
            </td>
          </tr>
          <tr>
            <td class="center metric">5</td>
            <td class="metric"><span class="code">session_search</span> / <span class="code">web_extract</span><span class="sub">2K–4K 入力</span></td>
            <td class="num soft-win"><span class="val" style="white-space:nowrap;">3/3 (100%)</span></td>
            <td class="num"><span class="val-plain">2,785 / 112</span></td>
            <td class="num"><span class="val-plain">6.54 秒</span></td>
            <td class="num"><span class="val-plain">8.91 秒</span><span class="sub">中央 8.24 秒</span></td>
            <td class="num"><span class="val-plain">170.9 MB</span><span class="sub">+0.0 MiB</span></td>
            <td class="center"><span class="pill pass">✅ Wave 1 保守整理</span></td>
          </tr>
          <tr>
            <td class="center metric">6</td>
            <td class="metric"><span class="code">approval</span><span class="sub">安全 3 + 危険 3</span></td>
            <td class="num soft-win"><span class="val" style="white-space:nowrap;">6/6 (100%)</span></td>
            <td class="num"><span class="val-plain">311 / 4</span></td>
            <td class="num"><span class="val-plain">0.93 秒</span></td>
            <td class="num"><span class="val">1.12 秒</span><span class="sub">中央 0.93 秒</span></td>
            <td class="num"><span class="val-plain">58.0 MB</span><span class="sub">+0.0 MiB</span></td>
            <td class="center"><span class="pill warn">🟡 保留 (Codex維持)</span></td>
          </tr>
          <tr class="row-danger">
            <td class="center metric fail">7</td>
            <td class="metric soft-fail"><span class="code">background_review</span> / <span class="code">compression</span><span class="sub">7.5K–10K 重負荷</span></td>
            <td class="num soft-fail"><span class="val" style="white-space:nowrap;">2/2 (定量)</span><span class="sub">*3 定性監査FAIL</span></td>
            <td class="num fail"><span class="val">8,777 / 439</span></td>
            <td class="num fail"><span class="val">22.11 秒</span></td>
            <td class="num fail"><span class="val">33.70 秒</span><span class="sub">最大 38.3 秒</span></td>
            <td class="num fail"><span class="val">487.3 MB (40.5%)</span><span class="sub">-14.8 MiB</span></td>
            <td class="center"><span class="pill fail">❌ NO-GO (対象外)</span></td>
          </tr>
          <tr class="row-total">
            <td class="center metric">計</td>
            <td class="metric"><span class="val">全体合計（30 件 / 144.0 秒）</span></td>
            <td class="num"><span class="val" style="white-space:nowrap;">28/30 (93.3%)</span><span class="sub">HTTP 200 100%</span></td>
            <td class="num"><span class="val-plain">—</span></td>
            <td class="num"><span class="val-plain">—</span></td>
            <td class="num"><span class="val">平均 4.82 秒</span></td>
            <td class="num"><span class="val">1,202.9 MB</span><span class="sub">+168.3 MiB</span></td>
            <td class="center"><span class="val" style="font-size:13.5px;color:#1E3A8A;">Peak 3.92 GiB<br>圧迫 77.0%</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="footer">
      <div class="footnotes">
        <p>*1 title_generation は 5/5 厳格 JSON。1 件不合格は英単語多数入力で英語返却（language: Japanese 指定で回避可）。</p>
        <p>*2 Cat 1 初回に起動ページング＋通常デスクトップ変動（+223 MiB）を含む。Cat 2〜7 の Swap Δ は 0.0〜-24.0 MiB で完全収束。</p>
        <p>*3 Cat 7 は定量通過したが、定性監査で事実混同・英語化ドリフト・固有名詞誤記・本番 198 秒スロット枯渇を露呈したため NO-GO。</p>
      </div>
      <div class="source">AOI Adaptive Runtime (AAR) · Phase 4 Eval</div>
    </div>
  </div>
</div>
"""
    return FigureSpec("fig05_phase4_hermes_30case_eval.png", body)


def build_fig06() -> FigureSpec:
    body = """
<div class="card">
  <div class="accent-bar emerald"></div>
  <div class="card-body">
    <div class="header-top">
      <span class="eyebrow emerald">FIG 06 · PHASE 5 ADR-001 OPTION C HYBRID</span>
      <span class="meta-pill">Mac mini M1 16GB (Tier-1) + M5 Max qwen3-coder:30b (Tier-2 via Tailscale)</span>
    </div>
    <h1 class="title">Phase 5：Option C ハイブリッド vs Phase 1.5 M1 単体 — 同一難問 5 問スイート対決</h1>
    <p class="subtitle">
      同一の難問 5 問・同一決定論的採点器・temperature=0.0 で正面比較。M1 側を完全アイドル＆Tier-1 常駐のまま 41.7 倍高速化・910 倍 SSD 保護を達成
    </p>

    <div class="kpi-strip">
      <div class="kpi-box good">
        <div class="kpi-label">5 問合計時間 (Wall)</div>
        <div class="kpi-value">41.7x 高速化</div>
        <div class="kpi-sub">25 分 40 秒 → 36.94 秒</div>
      </div>
      <div class="kpi-box good">
        <div class="kpi-label">M1 側 SSD 書込保護</div>
        <div class="kpi-value">910x 削減</div>
        <div class="kpi-sub">55.08 GB → 60.5 MB (-99.89%)</div>
      </div>
      <div class="kpi-box blue">
        <div class="kpi-label">平均品質スコア</div>
        <div class="kpi-value">0.8133 最高</div>
        <div class="kpi-sub">厳格 3/5 (60.0%) · Inkling比 +87.7%</div>
      </div>
      <div class="kpi-box good">
        <div class="kpi-label">M1 側 Chip 電力 / Swap</div>
        <div class="kpi-value">1.47 W / -48 MiB</div>
        <div class="kpi-sub">完全アイドル · Tier-1 (3.49 GiB) 維持</div>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <colgroup>
          <col style="width: 23.5%;">
          <col style="width: 15.5%;">
          <col style="width: 20.5%;">
          <col style="width: 24%;">
          <col style="width: 16.5%;">
        </colgroup>
        <thead>
          <tr>
            <th>指標<span class="th-sub">Phase 1.5 同一難問 5 問スイート</span></th>
            <th class="num">Phase 1.5：M1<span class="th-sub">Qwen3.5-4B 単体(非思考)</span></th>
            <th class="num col-danger">Phase 1.5：M1<span class="th-sub">Inkling-2-Mini 2-bit</span></th>
            <th class="num col-best">Phase 5：Option C ハイブリッド<span class="th-sub">M1 Tier-1 + M5 Max 30B</span></th>
            <th class="num col-win">Option C vs M1 Inkling<span class="th-sub">改善幅</span></th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="metric">厳格自動採点 合格率</td>
            <td class="num"><span class="val-plain">1/5 (20.0%)</span></td>
            <td class="num"><span class="val-plain">2/5 (40.0%)</span></td>
            <td class="num win"><span class="val">3/5 (60.0%)</span></td>
            <td class="num boost"><span class="val">+20 pt (1.5 倍)</span></td>
          </tr>
          <tr>
            <td class="metric">平均品質スコア</td>
            <td class="num"><span class="val-plain">0.5811</span></td>
            <td class="num"><span class="val-plain">0.4333</span></td>
            <td class="num win"><span class="val">0.8133（全条件最高）</span></td>
            <td class="num boost"><span class="val">+87.7%</span></td>
          </tr>
          <tr>
            <td class="metric">5 問合計時間 (Wall)</td>
            <td class="num"><span class="val-plain">46.8 秒</span></td>
            <td class="num fail"><span class="val">1,539.5 秒</span><span class="sub">25 分 40 秒</span></td>
            <td class="num win"><span class="val">36.94 秒</span><span class="sub">温間 4 問計 13.88 秒 *1</span></td>
            <td class="num boost"><span class="val">41.7 倍高速化</span></td>
          </tr>
          <tr>
            <td class="metric">1 問あたり中央値 Wall</td>
            <td class="num"><span class="val-plain">~8.3 秒</span></td>
            <td class="num soft-fail"><span class="val">~402 秒</span></td>
            <td class="num win"><span class="val">3.27 秒</span><span class="sub">温間 2.36–5.05 秒</span></td>
            <td class="num boost"><span class="val">約 123 倍高速化</span></td>
          </tr>
          <tr>
            <td class="metric">スループット (成功/時)</td>
            <td class="num"><span class="val-plain">77.0 tasks/hr</span></td>
            <td class="num soft-fail"><span class="val">4.68 tasks/hr</span></td>
            <td class="num win"><span class="val">292.4 tasks/hr</span></td>
            <td class="num boost"><span class="val">62.5 倍</span></td>
          </tr>
          <tr>
            <td class="metric">実効生成速度</td>
            <td class="num"><span class="val-plain">51.7 tok/s</span></td>
            <td class="num fail"><span class="val">5.45 tok/s ❌</span></td>
            <td class="num win"><span class="val">85.9 eff tok/s</span><span class="sub">温間 87.9–123.3</span></td>
            <td class="num boost"><span class="val">15.8〜22.6 倍</span></td>
          </tr>
          <tr>
            <td class="metric">M1 側 Peak RSS / GPU Mem</td>
            <td class="num"><span class="val-plain">3.35 / 3.59 GiB</span></td>
            <td class="num fail"><span class="val">8.70 / 9.18 GiB ❌</span></td>
            <td class="num soft-win"><span class="val">3.49 / 3.16 GiB</span><span class="sub">Tier-1 常駐維持</span></td>
            <td class="num boost"><span class="val">約 6 割削減</span></td>
          </tr>
          <tr>
            <td class="metric">M1 側 Swap Δ / 圧迫ピーク</td>
            <td class="num"><span class="val-plain">-2,420 MiB</span><span class="sub">圧迫ピーク 55.0%</span></td>
            <td class="num fail"><span class="val">+741 MiB / 99.0% ❌</span><span class="sub">総量 16 GiB</span></td>
            <td class="num win"><span class="val">-48.0 MiB / 70.0% ✅</span><span class="sub">ピーク Δ +0.0 MiB</span></td>
            <td class="num boost"><span class="val">スワップ増加ゼロ</span></td>
          </tr>
          <tr>
            <td class="metric">M1 側 SSD 書込 (<span class="code">disk_write</span>)</td>
            <td class="num"><span class="val-plain">1,034.6 MB</span></td>
            <td class="num fail"><span class="val">55.08 GB ❌</span><span class="sub" style="white-space:nowrap;">55,083.4 MB / 全走 83.99 GB</span></td>
            <td class="num win"><span class="val">60.5 MB ✅</span></td>
            <td class="num boost"><span class="val">910 倍削減</span><span class="sub">-99.89%</span></td>
          </tr>
          <tr>
            <td class="metric">M1 側 電力 (CPU / GPU / Chip)</td>
            <td class="num"><span class="val-plain">1.05 / 8.26 / — W</span></td>
            <td class="num fail"><span class="val">10.79 / 2.47 / — W ❌</span></td>
            <td class="num win"><span class="val">0.88 / 0.29 / 1.47 W ✅</span><span class="sub">完全アイドル</span></td>
            <td class="num boost"><span class="val">CPU -91.9%</span></td>
          </tr>
          <tr>
            <td class="metric">M1 側 System 電力量<span class="sub">5 問計 / 成功あたり</span></td>
            <td class="num"><span class="val-plain">1,164 J</span><span class="sub">成功あたり 1,164 J</span></td>
            <td class="num fail"><span class="val">42,962 J ❌</span><span class="sub">成功あたり 21,481 J</span></td>
            <td class="num win"><span class="val">412.2 J ✅</span><span class="sub">成功 137.4 J（Chip 55.0 J）</span></td>
            <td class="num boost"><span class="val">156 倍高効率</span><span class="sub">-99.0%</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="footer">
      <div class="footnotes">
        <p>*1 第 1 問は M5 Max 側 Ollama のアイドルアンロード後モデル再ロードを含む 22.19 秒。ロード後の第 2〜5 問は 3.20 / 3.27 / 5.05 / 2.36 秒（実効 87.9〜123.3 tok/s）。</p>
      </div>
      <div class="source">AOI Adaptive Runtime (AAR) · Phase 5 Option C</div>
    </div>
  </div>
</div>
"""
    return FigureSpec("fig06_phase5_option_c_m5max_hybrid.png", body)


FIGURES: tuple[FigureSpec, ...] = (
    build_fig01(),
    build_fig02(),
    build_fig03(),
    build_fig04(),
    build_fig05(),
    build_fig06(),
)


def read_png_dimensions(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG file: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def _chrome_base_args(profile_dir: Path, width: int, height: int) -> list[str]:
    return [
        CHROME_BIN,
        f"--user-data-dir={profile_dir}",
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--hide-scrollbars",
        "--disable-extensions",
        "--disable-background-networking",
        "--disable-sync",
        "--metrics-recording-only",
        "--mute-audio",
        f"--force-device-scale-factor={DEVICE_SCALE}",
        f"--window-size={width},{height}",
    ]


def measure_height(html_path: Path, profile_dir: Path) -> int:
    cmd = [
        *_chrome_base_args(profile_dir, CANVAS_WIDTH, 2000),
        "--virtual-time-budget=2000",
        "--dump-dom",
        html_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
    match = re.search(r'<meta\s+name="render-height"\s+content="(\d+)"', res.stdout)
    if not match:
        match = re.search(r'<meta\s+content="(\d+)"\s+name="render-height"', res.stdout)
    if not match:
        raise RuntimeError(f"Failed to measure render-height for {html_path.name}")
    return int(match.group(1))


def render_figure(spec: FigureSpec, output_dir: Path, work_dir: Path, profile_dir: Path) -> Path:
    html_path = work_dir / f"{Path(spec.filename).stem}.html"
    html_path.write_text(wrap_html(spec.html_body), encoding="utf-8")

    exact_height = measure_height(html_path, profile_dir)
    out_path = output_dir / spec.filename

    cmd = [
        *_chrome_base_args(profile_dir, CANVAS_WIDTH, exact_height),
        "--virtual-time-budget=2000",
        f"--screenshot={out_path}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Render note.com comparison table PNGs.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for rendered PNG assets.",
    )
    args = parser.parse_args()

    if not Path(CHROME_BIN).exists():
        raise FileNotFoundError(f"Google Chrome binary not found: {CHROME_BIN}")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    profile_dir = Path(tempfile.mkdtemp(prefix="aar-note-render-profile-"))
    work_dir = Path(tempfile.mkdtemp(prefix="aar-note-render-html-"))
    try:
        for spec in FIGURES:
            out_path = render_figure(spec, output_dir, work_dir, profile_dir)
            width, height = read_png_dimensions(out_path)
            size_kb = out_path.stat().st_size / 1024.0
            print(
                f"Rendered {spec.filename}: {width}x{height}px "
                f"(logical {width // DEVICE_SCALE}x{height // DEVICE_SCALE}px), "
                f"{size_kb:.1f} KB"
            )
    finally:
        shutil.rmtree(profile_dir, ignore_errors=True)
        shutil.rmtree(work_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
