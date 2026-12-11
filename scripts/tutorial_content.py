"""Complete Beginner-to-Expert Visual Tutorial for NeDO-for-Video & NeDO-Solver v2.

Hosted inside the :8088 dashboard both as the 'Tutorial & Primer' tab AND at the dedicated path /tutorial.
Uses plain-English analogies, worked matrix/numerical examples, and theme-aware SVG diagrams (Day & Night).
"""

from __future__ import annotations


def build_tutorial_html() -> str:
    return """
    <article class="paper tutorial-doc">
      <!-- HERO -->
      <section class="paper-hero">
        <div class="kicker">Zero-Background Visual Guide &bull; Step-by-Step Interactive Primer</div>
        <h2 class="paper-title">How NeDO-Solver Accelerates 14B&ndash;33B Video AI: A Complete Plain-English Tutorial</h2>
        <p class="paper-authors">
          Built for readers starting from scratch &middot; Everyday analogies + worked matrix arithmetic + visual diagrams &middot; Covers Diffusion, Flow Matching, NeDO, ConvNeXt-3D, Attention, DAgger, VGG-16 &amp; Gram Matrices
        </p>

        <div class="callout-term">
          <b>How to read this guide:</b> You don&rsquo;t need a PhD in differential equations or deep learning.
          Every chapter starts with an <b>everyday analogy</b> (driving a car, sculpting marble, reading a flipbook),
          shows a <b>concrete small-matrix number example</b> you can verify in your head, and then introduces the exact
          notation used in our code and paper. Bookmark the standalone URL <code>/tutorial</code> anytime!
        </div>

        <!-- Chapter Jump Links -->
        <div class="toc-grid">
          <a class="toc-item" href="#tut-notation"><span>0.</span> Symbol Decoder Ring</a>
          <a class="toc-item" href="#tut-ch1"><span>1.</span> Video Tensors &amp; VAE</a>
          <a class="toc-item" href="#tut-ch2"><span>2.</span> Diffusion &amp; Flow ODEs</a>
          <a class="toc-item" href="#tut-ch3"><span>3.</span> Classical Solvers &amp; MoE Kink</a>
          <a class="toc-item" href="#tut-ch4"><span>4.</span> Original NeDO &amp; L-BFGS</a>
          <a class="toc-item" href="#tut-ch5"><span>5.</span> ConvNeXt-3D &amp; Attention</a>
          <a class="toc-item" href="#tut-ch6"><span>6.</span> Learned Sigma Schedule</a>
          <a class="toc-item" href="#tut-ch7"><span>7.</span> DAgger &amp; Exposure Bias</a>
          <a class="toc-item" href="#tut-ch8"><span>8.</span> VGG-16, Gram &amp; InnerRefiner</a>
          <a class="toc-item" href="#tut-ch9"><span>9.</span> End-to-End Walkthrough</a>
          <a class="toc-item" href="#tut-ch10"><span>10.</span> Visualizing Solver Internals</a>
          <a class="toc-item" href="#tut-ch11"><span>11.</span> Loss Functions &amp; Validation</a>
        </div>
      </section>

      <!-- CHAPTER 0: SYMBOL DECODER RING -->
      <section class="paper-sec" id="tut-notation">
        <h3>0. Plain-English Symbol Decoder Ring (Cheat Sheet)</h3>
        <p>Whenever you see a math symbol in this project, refer back to this 10-row dictionary:</p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Symbol</th>
                <th>Name</th>
                <th>Plain-English Meaning</th>
                <th>Everyday Analogy</th>
              </tr>
            </thead>
            <tbody>
              <tr><td><code>[B, C, T, H, W]</code></td><td>5D Video Tensor</td><td><code>B</code>atch, <code>C</code>hannels, <code>T</code>ime frames, <code>H</code>eight, <code>W</code>idth</td><td>A stack of <code>B</code> movie flipbooks, each <code>T</code> pages tall</td></tr>
              <tr><td><code>z<sub>k</sub></code></td><td>Latent at step <code>k</code></td><td>Compressed video grid currently being denoised</td><td>Half-carved block of marble at step <code>k</code></td></tr>
              <tr><td><code>&sigma;<sub>k</sub></code> (sigma)</td><td>Noise level (<code>1.0 &rarr; 0.0</code>)</td><td><code>1.0</code> = pure TV static; <code>0.0</code> = finished crisp video</td><td>Distance remaining to destination (<code>100% &rarr; 0%</code>)</td></tr>
              <tr><td><code>h<sub>k</sub> = &sigma;<sub>k</sub> &minus; &sigma;<sub>k+1</sub></code></td><td>Step size</td><td>How big a jump we take in one denoising step</td><td>How many miles we drive before checking the GPS again</td></tr>
              <tr><td><code>v<sub>k</sub></code></td><td>Velocity (from 14B DiT)</td><td>Direction to move <code>z<sub>k</sub></code> to remove noise</td><td>The GPS arrow pointing where to steer right now</td></tr>
              <tr><td><code>v<sub>cfg</sub></code></td><td>Guided Velocity</td><td><code>v<sub>uncond</sub> + w&middot;(v<sub>cond</sub> &minus; v<sub>uncond</sub>)</code></td><td>Steering away from generic blur and toward your prompt</td></tr>
              <tr><td><code>RMS(v)</code></td><td>Root-Mean-Square</td><td><code>&radic;(mean(v&sup2;))</code> &mdash; typical magnitude of all numbers in <code>v</code></td><td>Volume meter measuring how loud the signal is overall</td></tr>
              <tr><td><code>s<sub>k</sub></code></td><td>Trust-Region Scale</td><td>Multiplicative step dial: <code>s<sub>k</sub> = s<sub>k&minus;1</sub>&middot;exp(l<sub>k</sub>)</code></td><td>Cruise control dial (&gt;1 = speed up, &lt;1 = brake)</td></tr>
              <tr><td><code>&Delta;z<sub>k</sub></code></td><td>Actual Displacement</td><td>Actual change applied: <code>z<sub>k+1</sub> &minus; z<sub>k</sub></code></td><td>How far the car *actually* moved after lane-keep assist</td></tr>
              <tr><td><code>sg(&middot;)</code></td><td>Stop-Gradient (Detach)</td><td>Treat a tensor as a fixed constant during backprop</td><td>Locking the teacher&rsquo;s ruler so only the student learns</td></tr>
            </tbody>
          </table>
        </div>
      </section>

      <!-- CHAPTER 1: VIDEO TENSORS & VAE -->
      <section class="paper-sec" id="tut-ch1">
        <h3>1. What Is a Video Tensor (<code>[B, C, T, H, W]</code>) &amp; Why Do We Compress It with a VAE?</h3>
        <div class="primer-box">
          <b>Simplifying Primer &mdash; The Flipbook &amp; Shorthand Notebook:</b>
          A 2-second HD video (33 frames of <code>480&times;832</code> RGB pixels) contains <b>39.5 million individual color numbers</b>.
          Running a 14-billion-parameter AI directly on 39.5 million pixels would take hours!
          So first, a frozen translator called a <b>VAE (Variational Autoencoder)</b> compresses the video into a tiny 3D shorthand grid
          (<code>8&times;</code> smaller height, <code>8&times;</code> smaller width, <code>4&times;</code> fewer frames = <b>44&times; fewer numbers!</b>).
          All denoising happens in this compact <b>latent space</b>; at the very end, the <b>VAE Decoder</b> expands it back into crisp RGB pixels.
        </div>

        <div class="two-col">
          <div class="sub-card">
            <h4>Concrete Matrix Example: Pixels &rarr; Compact Latent</h4>
            <p>Imagine a tiny <code>4&times;4</code> grayscale image patch (16 pixel numbers) compressed <code>2&times;</code> by a VAE into a <code>2&times;2</code> latent grid (4 summary numbers):</p>
            <div class="matrix-row">
              <div class="mat-box">
                <div class="mat-title">Raw Pixels (4&times;4 = 16 nums)</div>
                <pre class="mat-pre">[ 0.1  0.2 | 0.8  0.9 ]
[ 0.1  0.2 | 0.9  0.8 ]
-----------+-----------
[ 0.2  0.3 | 0.7  0.8 ]
[ 0.2  0.1 | 0.8  0.7 ]</pre>
              </div>
              <div class="mat-arrow">&xrarr;<br><span>VAE Enc</span></div>
              <div class="mat-box hl-mat">
                <div class="mat-title">Latent z (2&times;2 = 4 nums)</div>
                <pre class="mat-pre">[ -0.70   +0.85 ]
[ -0.60   +0.72 ]</pre>
              </div>
            </div>
            <p style="margin-top:8px">In <b>Wan2.2-A14B</b>, the exact compression is:</p>
            <ul class="paper-list">
              <li><b>RGB Video:</b> <code>[B=1, C=3, T=33, H=480, W=832]</code> = <code>39,536,640</code> values</li>
              <li><b>VAE Latent <code>z</code>:</b> <code>[B=1, C=16, T=9, H=60, W=104]</code> = <code>898,560</code> values (<b>44&times; smaller!</b>)</li>
            </ul>
          </div>

          <div class="sub-card">
            <h4>Why Image-to-Video (I2V) Adds a Frame-0 Anchor</h4>
            <p>
              In Image-to-Video, you upload a crisp starting photo (say, a golden retriever in a yard).
              The VAE encodes that start photo into Frame 0 of a 20-channel conditioning tensor (<code>4</code> mask channels telling the AI
              <i>&ldquo;Frame 0 is known; Frames 1&ndash;32 must be generated&rdquo;</i> + <code>16</code> latent channels of the start image).
            </p>
            <p style="margin-top:8px">
              At every denoising step, this conditioning tensor is glued alongside the noisy video latent <code>z<sub>k</sub></code>
              (<code>16 + 20 = 36 channels</code>) and handed to the frozen 14B Video Transformer (<b>DiT</b>).
            </p>
          </div>
        </div>
      </section>

      <!-- CHAPTER 2: DIFFUSION & FLOW MATCHING -->
      <section class="paper-sec" id="tut-ch2">
        <h3>2. How Video Diffusion (Rectified Flow) Turns Pure Noise into a Video</h3>
        <div class="primer-box">
          <b>Simplifying Primer &mdash; Driving Down a Winding Mountain Road:</b>
          Creating a video starts at <b>pure random static</b> (<code>&sigma; = 1.0</code>, top of the mountain) and ends at a <b>clean video</b>
          (<code>&sigma; = 0.0</code>, bottom of the mountain). At any point <code>z<sub>k</sub></code> along the way, the huge frozen 14B DiT acts like a
          <b>GPS</b>: you show it where you are, and it outputs a velocity arrow <code>v<sub>k</sub></code> pointing downhill toward a real video.
        </div>

        <figure class="fig-box">
          <svg viewBox="0 0 1080 265" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Curved ODE path vs 40 tiny steps vs 8 giant Euler steps vs NeDO-Solver">
            <defs>
              <marker id="tArrP" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-primary"/>
              </marker>
              <marker id="tArrG" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-green"/>
              </marker>
              <marker id="tArrA" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-amber"/>
              </marker>
            </defs>
            <rect x="0" y="0" width="1080" height="265" rx="10" class="svg-bg"/>

            <!-- Start & End Nodes -->
            <rect x="24" y="160" width="142" height="72" rx="8" class="svg-card"/>
            <text x="95" y="186" text-anchor="middle" class="svg-kicker">START (&sigma; = 1.0)</text>
            <text x="95" y="206" text-anchor="middle" class="svg-title">Pure Noise z&#8320;</text>
            <text x="95" y="223" text-anchor="middle" class="svg-muted">Random Gaussian</text>

            <rect x="908" y="150" width="150" height="82" rx="8" class="svg-card-green"/>
            <text x="983" y="176" text-anchor="middle" class="svg-kicker-g">GOAL (&sigma; = 0.0)</text>
            <text x="983" y="198" text-anchor="middle" class="svg-title">Clean Video z*</text>
            <text x="983" y="218" text-anchor="middle" class="svg-small-g">Sharp fur &amp; motion</text>

            <!-- True Curved 40-step Teacher Path -->
            <path d="M 166 192 C 340 42, 680 35, 905 186" fill="none" class="svg-line-p" stroke-width="3" marker-end="url(#tArrP)"/>
            <text x="530" y="42" text-anchor="middle" class="svg-kicker-p">TRUE 40-STEP TEACHER CURVE (205s &mdash; hugs every curve, very slow)</text>

            <!-- Naive 8-step Straight Euler Overshoot -->
            <path d="M 166 192 L 385 68 L 650 38 L 915 74" fill="none" class="svg-line-a-dash" stroke-width="2.5" marker-end="url(#tArrA)"/>
            <circle cx="385" cy="68" r="5" fill="var(--amber)"/>
            <circle cx="650" cy="38" r="5" fill="var(--amber)"/>
            <rect x="750" y="54" width="148" height="44" rx="6" class="svg-card-amber"/>
            <text x="824" y="72" text-anchor="middle" class="svg-amber-sm">NAIVE 8-STEP EULER</text>
            <text x="824" y="88" text-anchor="middle" class="svg-muted">Overshoots curve &rarr; blur!</text>

            <!-- NeDO-Solver 8-step Curved Shortcut -->
            <path d="M 166 192 Q 355 96, 535 90 Q 725 84, 905 186" fill="none" class="svg-line-g" stroke-width="3" marker-end="url(#tArrG)"/>
            <circle cx="355" cy="118" r="5" fill="var(--green)"/>
            <circle cx="535" cy="90" r="5" fill="var(--green)"/>
            <circle cx="725" cy="112" r="5" fill="var(--green)"/>
            <rect x="410" y="138" width="290" height="58" rx="7" class="svg-card-green"/>
            <text x="555" y="160" text-anchor="middle" class="svg-kicker-g">NEDO-SOLVER (8 STEPS &bull; 41s &bull; 5&times; FASTER)</text>
            <text x="555" y="180" text-anchor="middle" class="svg-sub">Predicts curvature from history &rarr; lands right on z*!</text>
          </svg>
          <figcaption><b>Tutorial Fig. 1 &mdash; Why Giant Straight Steps Miss the Target:</b> Taking 40 tiny steps hugs the curved path accurately (205s). Taking 8 giant straight Euler steps flies off the tangent (overshoot/blur). <code>NeDO-Solver</code> uses past curvature to bend each giant step cleanly onto the exact destination in 41s.</figcaption>
        </figure>

        <div class="two-col">
          <div class="sub-card">
            <h4>Worked Calculation #1: One Euler Step</h4>
            <p>The simplest ODE step formula is:</p>
            <p><code>z<sub>next</sub> = z<sub>k</sub> &minus; h<sub>k</sub> &middot; v<sub>k</sub></code> &nbsp; where <code>h<sub>k</sub> = &sigma;<sub>k</sub> &minus; &sigma;<sub>k+1</sub></code></p>
            <p style="margin-top:6px"><b>Plug in real numbers</b> for a single voxel in <code>z</code>:</p>
            <ul class="paper-list">
              <li>Current noisy value: <code>z<sub>k</sub> = 0.80</code> at noise level <code>&sigma;<sub>k</sub> = 0.90</code></li>
              <li>Next target noise level: <code>&sigma;<sub>k+1</sub> = 0.70</code> &rArr; step size <code>h<sub>k</sub> = 0.90 &minus; 0.70 = 0.20</code></li>
              <li>14B DiT predicts velocity: <code>v<sub>k</sub> = +1.50</code></li>
              <li>Result: <code>z<sub>next</sub> = 0.80 &minus; (0.20 &times; 1.50) = 0.80 &minus; 0.30 = <b>0.50</b></code></li>
            </ul>
          </div>
          <div class="sub-card">
            <h4>Worked Calculation #2: Classifier-Free Guidance (CFG)</h4>
            <p>To make the video faithfully obey your text prompt, Wan2.2 runs the DiT <b>twice</b> per step:</p>
            <ul class="paper-list">
              <li><code>v<sub>cond</sub> = 2.0</code> (with your prompt: <i>&ldquo;golden retriever running&rdquo;</i>)</li>
              <li><code>v<sub>uncond</sub> = 1.2</code> (with negative prompt: <i>&ldquo;blurry, distorted&rdquo;</i>)</li>
              <li>Prompt direction: <code>v<sub>&Delta;</sub> = v<sub>cond</sub> &minus; v<sub>uncond</sub> = 2.0 &minus; 1.2 = +0.8</code></li>
              <li>With guidance weight <code>w = 3.5</code>: <code>v<sub>cfg</sub> = 1.2 + 3.5 &times; 0.8 = <b>4.0</b></code></li>
            </ul>
            <p style="margin-top:6px"><i>Key insight:</i> High CFG makes the road <b>much curvier</b>! That&rsquo;s why <code>NeDO-Solver</code> separates <code>v<sub>&Delta;</sub></code> explicitly so giant steps don&rsquo;t oversaturate colors.</p>
          </div>
        </div>

        <div class="primer-box" style="margin-top:16px">
          <b>Deep Dive &mdash; What Exactly Are &ldquo;Flow&rdquo; and &ldquo;Velocity&rdquo; in Flow-Based Models?</b><br>
          Imagine pouring a cloud of floating confetti (<b>pure random noise <code>&epsilon;</code></b>) into a magical river whose currents carry every confetti speck smoothly to a crisp finished video (<b>clean latent <code>z<sub>0</sub></code></b>):
          <ul class="paper-list" style="margin-top:6px">
            <li><b>The Flow (<code>z(&sigma;)</code>):</b> The entire smooth moving trajectory from noise (<code>&sigma;=1</code>) to clean video (<code>&sigma;=0</code>). During DiT pre-training, the model sees simple straight-line blends: <code>z(&sigma;) = (1 &minus; &sigma;)&middot;z<sub>0</sub> + &sigma;&middot;&epsilon;</code>.</li>
            <li><b>The Velocity (<code>v(z, &sigma;) = dz/d&sigma;</code>):</b> The local current arrow (speed + direction) at position <code>z</code> and time <code>&sigma;</code>. Along one straight blend, the ideal velocity is constant: <code>v* = &epsilon; &minus; z<sub>0</sub></code> (<b>Wan</b>, sign <code>s = &minus;1</code>) or <code>v* = z<sub>0</sub> &minus; &epsilon;</code> (<b>MiniMax-H3</b>, sign <code>s = +1</code>).</li>
            <li><b>Why Does the Real Flow Curve if Training Lines Are Straight?</b> Because at high noise (<code>&sigma; &approx; 0.9</code>), the <i>same</i> noisy cloud <code>z</code> could turn into a dog running left OR a dog jumping right! The DiT can only predict the <b>conditional average</b> of all compatible velocities (<code>v<sub>&theta;</sub>(z, &sigma;) = E[v* | z(&sigma;)=z]</code>). As noise shrinks and the scene commits to one specific dog, that average arrow <b>rotates and bends</b> &mdash; creating curvature (and on Wan2.2 MoE, an extra sharp kink at <code>&sigma;=0.900</code> when the two 14B experts swap!).</li>
          </ul>
        </div>

        <div class="two-col" style="margin-top:12px">
          <div class="sub-card">
            <h4>Worked Matrix Example: Straight Blend &rarr; Velocity &rarr; Clean Forecast (<code>z&#770;<sub>0</sub></code>)</h4>
            <p>Suppose a <code>1&times;2</code> latent starts at noise <code>&epsilon; = [+2.0, &minus;1.0]</code> and targets clean video <code>z<sub>0</sub> = [+0.4, +0.6]</code> (Wan sign <code>s = &minus;1</code>):</p>
            <ul class="paper-list">
              <li><b>True constant velocity:</b> <code>v* = &epsilon; &minus; z<sub>0</sub> = [2.0&minus;0.4, &minus;1.0&minus;0.6] = [<b>+1.6, &minus;1.6</b>]</code></li>
              <li><b>Halfway position (<code>&sigma; = 0.5</code>):</b> <code>z(0.5) = 0.5&middot;z<sub>0</sub> + 0.5&middot;&epsilon; = [<b>+1.2, &minus;0.2</b>]</code></li>
              <li><b>One-step clean forecast from <i>any</i> <code>&sigma;</code>:</b> <code>z&#770;<sub>0</sub> = z(&sigma;) &minus; &sigma;&middot;v = [1.2, &minus;0.2] &minus; 0.5&middot;[1.6, &minus;1.6] = [<b>+0.4, +0.6</b>]</code> (recovers <code>z<sub>0</sub></code>!)</li>
            </ul>
            <p style="margin-top:6px">When velocity <b>curves</b> (so <code>v<sub>k</sub> &ne; v<sub>k&minus;1</sub></code>), naive Euler assumes <code>v</code> stays frozen across the whole jump <code>h<sub>k</sub></code> and misses <code>z<sub>0</sub></code>; <b>NeDO-Solver</b> reads the velocity change <code>(v<sub>k</sub> &minus; v<sub>k&minus;1</sub>, v<sub>k&minus;1</sub> &minus; v<sub>k&minus;2</sub>, &hellip;)</code> to predict how the river bends ahead!</p>
          </div>
          <div class="sub-card">
            <h4>Two Sign Conventions Across Our Models</h4>
            <ul class="paper-list">
              <li><b>Wan2.1 / Wan2.2-5B / Wan2.2-A14B (<code>s = &minus;1</code>):</b> Velocity points <i>toward noise</i> (<code>v = &epsilon; &minus; z<sub>0</sub></code>), so denoising <b>subtracts</b>: <code>z<sub>next</sub> = z<sub>k</sub> &minus; h<sub>k</sub>&middot;v<sub>eff</sub></code>.</li>
              <li><b>MiniMax-H3 FL2VA (<code>s = +1</code>):</b> Velocity points <i>toward clean data</i> (<code>v = z<sub>0</sub> &minus; &epsilon;</code>), so denoising <b>adds</b>: <code>z<sub>next</sub> = z<sub>k</sub> + h<sub>k</sub>&middot;v<sub>eff</sub></code>.</li>
            </ul>
            <p style="margin-top:8px">Both obey the exact same physics: <code>z<sub>next</sub> = z<sub>k</sub> + s &middot; h<sub>k</sub> &middot; v<sub>eff</sub></code> with <code>h<sub>k</sub> = &sigma;<sub>k</sub> &minus; &sigma;<sub>k+1</sub> &gt; 0</code>!</p>
          </div>
        </div>
      </section>

      <!-- CHAPTER 3: CLASSICAL SOLVERS & MOE BOUNDARY KINK -->
      <section class="paper-sec" id="tut-ch3">
        <h3>3. Why Classical Solvers (<code>UniPC</code>) Stumble at Low Steps &amp; Across Dual-Expert MoE</h3>
        <div class="primer-box">
          <b>Simplifying Primer &mdash; The Relay Race Handoff:</b>
          <b>Wan2.2-I2V-A14B</b> isn&rsquo;t one 14B model &mdash; it is <b>two 14B specialists</b> (Mixture-of-Experts, 28B total!):
          <br>&bull; <b>Runner 1 (High-Noise 14B, <code>&sigma; &ge; 0.900</code>):</b> Big-brush painter who decides where the dog walks and how the camera pans.
          <br>&bull; <b>Runner 2 (Low-Noise 14B, <code>&sigma; &lt; 0.900</code>):</b> Fine-brush artist who paints individual fur strands, teeth, grass blades, and bike spokes.
        </div>
        <p>
          Classical solvers like <b>UniPC</b> fit a rigid global polynomial through the last 2 velocities using the <b>exact same scalar weight for every pixel and every channel</b>.
          Two things go wrong at 6&ndash;8 steps:
        </p>
        <ol class="paper-list">
          <li><b>One-Size-Fits-All Blindness:</b> Moving dog legs have totally different curvature than static grass or flat sky, yet UniPC forces one single scalar formula across the entire video.</li>
          <li><b>The MoE Boundary Kink at <code>&sigma; = 0.900</code>:</b> Right after the handoff from High-Noise 14B to Low-Noise 14B, the velocity vector shifts abruptly (different neural weights!). UniPC blindly subtracts the old High-Noise velocity from the new Low-Noise velocity, producing a polynomial spike that hallucinates artifacts (like a giant blue ghost boat in our 6-step <code>surf</code> test!).</li>
        </ol>
        <p>
          <b>How NeDO fixes the handoff (1-Bit Expert-Switch Gate):</b> We pass a simple 1-bit flag <code>e<sub>k</sub> &isin; {0, 1}</code>
          (<code>0 = High-Noise</code>, <code>1 = Low-Noise</code>). On the exact step where <code>e<sub>k</sub> &ne; e<sub>k&minus;1</sub></code>,
          a learned per-channel sigmoid gate <code>g = sigmoid(...)</code> (initialized near <code>0.12</code>) gently dampens stale High-Noise momentum:
          <code>&Delta;v<sub>1</sub> = g &middot; (v<sub>k</sub> &minus; v<sub>k&minus;1</sub>)</code> &mdash; eliminating the kink cleanly!
        </p>
      </section>

      <!-- CHAPTER 4: ORIGINAL NEDO & L-BFGS HISTORY -->
      <section class="paper-sec" id="tut-ch4">
        <h3>4. The Original <i>Neural Deformable Optimizer</i> (NeDO) Idea: Learned L-BFGS + Scale Control</h3>
        <div class="primer-box">
          <b>Simplifying Primer &mdash; Why Memory + Normalized Speed Makes Any Optimizer 10&times; Smarter:</b>
          In December 2026, Zhou et al. (NVIDIA &amp; Dalian Univ.) built <b>NeDO</b> for cloth physics simulation.
          Instead of asking a huge neural network to guess the final answer in one shot, they built a <b>tiny learned optimizer</b>
          that reads only <b>(1) the last 3 gradients/velocities</b> and <b>(2) the last 3 actual moves made</b>, normalizes them by one shared ruler,
          and splits its decision into <b>Direction</b> (where to go) &times; <b>Global Scale Dial</b> (how aggressively to step).
        </div>

        <div class="two-col">
          <div class="sub-card">
            <h4>Worked Matrix Example: Shared-RMS Normalization (<code>h<sub>his</sub> = 3</code>)</h4>
            <p>Suppose our current <code>2&times;2</code> velocity matrix is <code>v<sub>k</sub></code> and the previous step was <code>v<sub>k&minus;1</sub></code>:</p>
            <div class="matrix-row">
              <div class="mat-box">
                <div class="mat-title">v<sub>k</sub> (Current)</div>
                <pre class="mat-pre">[ 2.0  0.0 ]
[ 0.0  2.0 ]</pre>
              </div>
              <div class="mat-box">
                <div class="mat-title">v<sub>k&minus;1</sub> (Prev Step)</div>
                <pre class="mat-pre">[ 1.0  0.0 ]
[ 0.0  3.0 ]</pre>
              </div>
            </div>
            <p style="margin-top:8px"><b>Step 1 &mdash; Compute ONE shared ruler <code>RMS(v<sub>k</sub>)</code>:</b><br>
            <code>RMS(v<sub>k</sub>) = &radic;((2&sup2; + 0&sup2; + 0&sup2; + 2&sup2;) / 4) = &radic;(8/4) = <b>1.414</b></code></p>
            <p style="margin-top:6px"><b>Step 2 &mdash; Divide ALL 4 history steps by the SAME <code>1.414</code>:</b></p>
            <div class="matrix-row">
              <div class="mat-box hl-mat">
                <div class="mat-title">v&#771;<sub>k</sub> = v<sub>k</sub> / 1.414</div>
                <pre class="mat-pre">[ 1.41  0.00 ]
[ 0.00  1.41 ]</pre>
              </div>
              <div class="mat-box hl-mat">
                <div class="mat-title">&Delta;v&#771;<sub>1</sub> = (v<sub>k&minus;1</sub>&minus;v<sub>k</sub>)/1.414</div>
                <pre class="mat-pre">[-0.71  0.00 ]
[ 0.00 +0.71 ]</pre>
              </div>
            </div>
            <p style="margin-top:8px"><i>Why this is magic:</i> Even if a scene is 100&times; louder or quieter, the normalized numbers stay around <code>[-2, +2]</code>, while the <b>exact ratio</b> between top-left (accelerating) and bottom-right (slowing down) is 100% preserved! Feeding 3 past velocities + 3 past actual moves <code>&Delta;z</code> gives the network true <b>L-BFGS curvature memory</b>.</p>
          </div>

          <div class="sub-card">
            <h4>Worked Calculation: Multiplicative Global Scale Dial</h4>
            <p>Instead of guessing an unconstrained step size from scratch, NeDO adjusts a running cruise-control dial <code>s<sub>k</sub></code> multiplicatively:</p>
            <p><code>s<sub>k</sub> = s<sub>k&minus;1</sub> &middot; exp(0.45 &middot; tanh(l<sub>k</sub>))</code></p>
            <ul class="paper-list">
              <li>Start at <code>s<sub>0</sub> = 1.00</code>.</li>
              <li>On a smooth straight segment, the global pool predicts <code>l<sub>1</sub> = +0.50</code> &rArr; <code>s<sub>1</sub> = 1.00 &times; e<sup>0.21</sup> = <b>1.23</b></code> (takes a bolder correction!).</li>
              <li>Near a tricky detail curve, it predicts <code>l<sub>2</sub> = &minus;0.80</code> &rArr; <code>s<sub>2</sub> = 1.23 &times; e<sup>&minus;0.30</sup> = <b>0.91</b></code> (brakes smoothly to avoid ringing!).</li>
            </ul>
            <p style="margin-top:8px"><b>Final Velocity Formula:</b><br>
            <code>v<sub>eff</sub> = v<sub>base</sub> + (RMS(v<sub>cfg</sub>) &middot; s<sub>global</sub> &middot; s<sub>local</sub>) &middot; d<sub>raw</sub></code></p>
            <p style="margin-top:6px">And because <code>d<sub>raw</sub></code> is <b>zero-initialized</b>, at training step 0 our entire 7.62M solver produces <b>exact Euler (<code>0.00e+00</code> difference)</b> and smoothly learns strictly better corrections from there!</p>
          </div>
        </div>
      </section>

      <!-- CHAPTER 5: CONVNEXT-3D, ATTENTION & SPLIT DUAL-EXPERT -->
      <section class="paper-sec" id="tut-ch5">
        <h3>5. Inside <code>NeDO-Solver v2</code>: Split Brains, ConvNeXt-3D &amp; Bottleneck Self-Attention</h3>
        <div class="primer-box">
          <b>Simplifying Primer &mdash; Two Specialist Co-Pilots with Local Mirrors + a Satellite Map:</b>
          A single tiny <code>279K</code> brain (<code>v1</code>) had to handle both big coarse motion AND microscopic fur textures at once,
          and its tiny <code>3&times;3</code> filters could only see ~23% of a 480p frame!
          In <b><code>NeDO-Solver v2</code> (<code>7.62M</code> total, <code>4.99 ms/step</code> = 0.10% of a 14B step!)</b> we give it:
          <br>&bull; <b>Two Dedicated Specialist Solvers:</b> <code>Solver_Hi</code> (<code>3.76M</code>) for High-Noise motion + <code>Solver_Lo</code> (<code>3.76M</code>) for Low-Noise textures (only one runs per step &rarr; <b>0% extra runtime cost!</b>).
          <br>&bull; <b>ConvNeXt-3D Blocks (Local Mirrors):</b> Wide <code>5&times;5</code> spatial + <code>3-tap</code> temporal depthwise filters + <code>LayerNorm</code> + <b>4&times;-expanded MLP</b> (exact modern CNN analog of NeDO&rsquo;s 4&times;-MLP!).
          <br>&bull; <b>Bottleneck 3D Self-Attention (Satellite Map):</b> At the coarsest <code>H/8 &times; W/8 &times; T</code> level (only 936 tokens at 480p!), every part of the video talks directly to every other frame and corner in <code>&lt;0.5 ms</code>!
        </div>

        <div class="two-col">
          <div class="sub-card">
            <h4>How a ConvNeXt-3D Block Computes (Matrix View)</h4>
            <ol class="paper-list">
              <li><b>Depthwise <code>5&times;5</code> Spatial + <code>3-tap</code> Temporal Conv:</b> Each of the <code>C</code> channels slides its own wide window over nearby pixels and adjacent frames <code>(t&minus;1, t, t+1)</code>.</li>
              <li><b><code>ChannelLayerNorm3d</code> + FiLM:</b> Normalizes the <code>C</code> numbers at each voxel to mean 0, std 1, then scales/shifts by noise level <code>&sigma;<sub>k</sub></code>: <code>h&middot;(1+&gamma;(&sigma;)) + &beta;(&sigma;)</code>.</li>
              <li><b>4&times;-Expanded Pointwise MLP:</b> Multiplies each voxel&rsquo;s <code>C</code>-vector by a <code>[C &times; 4C]</code> matrix &rarr; <code>GELU</code> &rarr; <code>[4C &times; C]</code> matrix. That&rsquo;s where deep nonlinear L-BFGS curvature reasoning happens!</li>
              <li><b>Residual Add:</b> <code>x<sub>out</sub> = x + &gamma;<sub>res</sub> &middot; h</code> (starts small at <code>&gamma;<sub>res</sub>=0.15</code> for rock-solid training).</li>
            </ol>
          </div>
          <div class="sub-card">
            <h4>How Bottleneck 3D Self-Attention Works (Matrix View)</h4>
            <p>At the bottleneck (<code>9&times;8&times;13 = 936</code> coarse 3D patches), each patch creates three small vectors: <b>Query (<code>Q</code>)</b> <i>(&ldquo;what am I looking for?&rdquo;)</i>, <b>Key (<code>K</code>)</b> <i>(&ldquo;what do I contain?&rdquo;)</i>, and <b>Value (<code>V</code>)</b> <i>(&ldquo;what info can I share?&rdquo;)</i>.</p>
            <div class="mat-box hl-mat" style="margin:8px 0">
              <div class="mat-title">Attention Formula (<code>3&times;3</code> patch toy example)</div>
              <pre class="mat-pre">Scores = softmax( Q &middot; K^T / &radic;d )   &larr; who matches whom?
         Patch0  Patch1  Patch2
Patch0 [  0.70    0.25    0.05 ]   &larr; dog's head looks mostly at
Patch1 [  0.30    0.60    0.10 ]     itself + dog's body in next frame,
Patch2 [  0.05    0.05    0.90 ]     ignoring distant fence!
Output = Scores &middot; V                &larr; weighted blend of global info</pre>
            </div>
            <p>This gives <code>NeDO-Solver v2</code> a <b>100% full-frame &amp; full-duration receptive field</b> so the dog&rsquo;s stride in Frame 24 stays consistent with Frame 0!</p>
          </div>
        </div>
      </section>

      <!-- CHAPTER 6: CO-LEARNED SIGMA SCHEDULE -->
      <section class="paper-sec" id="tut-ch6">
        <h3>6. Co-Optimized Non-Uniform Sigma Schedule (<code>LearnedSigmaSchedule</code> &mdash; 0 Extra NFEs!)</h3>
        <div class="primer-box">
          <b>Simplifying Primer &mdash; Smart Waypoints on a Winding Road:</b>
          If you only get 8 GPS checks for a 100-mile trip, placing them rigidly every 12.5 miles wastes stops on straight highways
          and leaves huge blind jumps through the curvy mountain hairpins!
          Instead, we let PyTorch <b>optimize the exact placement of our 8 noise levels</b> (always pinning <code>&sigma;<sub>0</sub>=1.0</code>,
          <code>&sigma;<sub>3</sub>=0.900</code> at the High&rarr;Low expert boundary, and <code>&sigma;<sub>8</sub>=0.0</code>).
        </div>

        <figure class="fig-box">
          <svg viewBox="0 0 1080 175" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Uniform vs Co-Learned 8-Step Sigma Schedule">
            <rect x="0" y="0" width="1080" height="175" rx="10" class="svg-bg"/>
            <!-- Top track: Uniform -->
            <text x="26" y="42" class="svg-small-b">Rigid Uniform Grid (v1):</text>
            <line x1="210" y1="38" x2="1040" y2="38" class="svg-line-a-dash"/>
            <circle cx="210" cy="38" r="5" fill="var(--amber)"/><text x="210" y="60" text-anchor="middle" class="svg-muted">1.00</text>
            <circle cx="242" cy="38" r="5" fill="var(--amber)"/>
            <circle cx="274" cy="38" r="5" fill="var(--amber)"/>
            <circle cx="305" cy="38" r="6" fill="var(--amber)"/><text x="305" y="60" text-anchor="middle" class="svg-amber-sm">~0.90</text>
            <circle cx="452" cy="38" r="5" fill="var(--amber)"/><text x="452" y="60" text-anchor="middle" class="svg-muted">0.72</text>
            <circle cx="599" cy="38" r="5" fill="var(--amber)"/><text x="599" y="60" text-anchor="middle" class="svg-muted">0.54</text>
            <circle cx="746" cy="38" r="5" fill="var(--amber)"/><text x="746" y="60" text-anchor="middle" class="svg-muted">0.36</text>
            <circle cx="893" cy="38" r="5" fill="var(--amber)"/><text x="893" y="60" text-anchor="middle" class="svg-muted">0.18</text>
            <circle cx="1040" cy="38" r="5" fill="var(--amber)"/><text x="1040" y="60" text-anchor="middle" class="svg-muted">0.00</text>

            <!-- Bottom track: Learned v2 -->
            <text x="26" y="122" class="svg-small-g">Co-Learned v2 Schedule:</text>
            <line x1="210" y1="118" x2="1040" y2="118" class="svg-line-g" stroke-width="3"/>
            <circle cx="210" cy="118" r="6" fill="var(--green)"/><text x="210" y="142" text-anchor="middle" class="svg-mono-sm">1.000</text>
            <circle cx="235" cy="118" r="5" fill="var(--green)"/>
            <circle cx="266" cy="118" r="5" fill="var(--green)"/>
            <circle cx="293" cy="118" r="7" fill="var(--accent)"/><text x="293" y="142" text-anchor="middle" class="svg-mono-sm">0.900 PIN</text>
            <circle cx="367" cy="118" r="5" fill="var(--green)"/><text x="367" y="142" text-anchor="middle" class="svg-mono-sm">0.811</text>
            <circle cx="445" cy="118" r="5" fill="var(--green)"/><text x="445" y="142" text-anchor="middle" class="svg-mono-sm">0.717</text>
            <circle cx="565" cy="118" r="5" fill="var(--green)"/><text x="565" y="142" text-anchor="middle" class="svg-mono-sm">0.572</text>
            <circle cx="724" cy="118" r="5" fill="var(--green)"/><text x="724" y="142" text-anchor="middle" class="svg-mono-sm">0.381</text>
            <circle cx="1040" cy="118" r="6" fill="var(--green)"/><text x="1040" y="142" text-anchor="middle" class="svg-mono-sm">0.000</text>

            <text x="630" y="164" text-anchor="middle" class="svg-sub">Just pinning 0.900 + optimizing spacing cut held-out Euler RMSE by &minus;12.8% before training, and dropped 8-step v2 RMSE to <b>0.0671</b> (beating 10-step v1)!</text>
          </svg>
          <figcaption><b>Tutorial Fig. 2 &mdash; Learned Non-Uniform Sigma Spacing:</b> Softmax-parameterized step gaps guarantee strictly decreasing sigmas and zero extra DiT evaluations.</figcaption>
        </figure>
      </section>

      <!-- CHAPTER 7: DAGGER & EXPOSURE BIAS -->
      <section class="paper-sec" id="tut-ch7">
        <h3>7. Why Offline Training Drifts &amp; How <b>DAgger</b> Fixes It (The Driving School Primer)</h3>
        <div class="primer-box">
          <b>Simplifying Primer &mdash; Learning to Drive on the Shoulder:</b>
          Imagine teaching a student to drive by ONLY showing video of a pro driving dead-center in the lane (<b>Stage 2 Offline Teacher-Forcing</b>).
          The student learns: <i>&ldquo;When centered, keep the wheel straight.&rdquo;</i>
          At test time, the student makes one tiny 2&deg; mistake and drifts onto the shoulder. Because they have <b>never practiced recovering from the shoulder</b>,
          they panic and drift farther off the road! This compounding error is called <b>exposure bias</b>.
          <br><br>
          <b>DAgger (Dataset Aggregation, Ross et al. 2011)</b> solves this in 2 rounds:
          (1) Let the student <b>actually drive</b> for 8 steps and record the real slightly-drifted states <code>z&#770;<sub>k</sub></code> it visits,
          (2) Ask the frozen 14B DiT what velocity <code>v<sub>DiT</sub>(z&#770;<sub>k</sub>)</code> it sees from <i>that</i> drifted spot,
          (3) Train the student to <b>steer straight back onto the teacher&rsquo;s center-lane target <code>z*(&sigma;<sub>k+1</sub>)</code></b>!
        </div>

        <figure class="fig-box">
          <svg viewBox="0 0 1080 235" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Exposure Bias vs DAgger Contractive Pull Diagram">
            <defs>
              <marker id="dArrP" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-primary"/>
              </marker>
              <marker id="dArrG" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-green"/>
              </marker>
              <marker id="dArrA" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                <path d="M 0 1 L 10 5 L 0 9 z" class="svg-arrow-amber"/>
              </marker>
            </defs>
            <rect x="0" y="0" width="1080" height="235" rx="10" class="svg-bg"/>

            <!-- Left Panel: Offline Exposure Bias -->
            <rect x="18" y="18" width="505" height="198" rx="9" class="svg-card"/>
            <text x="270" y="42" text-anchor="middle" class="svg-amber-sm">WITHOUT DAGGER: COMPOUNDING EXPOSURE BIAS</text>
            <line x1="48" y1="126" x2="490" y2="126" class="svg-line-p" stroke-width="2.5" marker-end="url(#dArrP)"/>
            <text x="270" y="148" text-anchor="middle" class="svg-mono-sm">40-Step Teacher Lane z*(&sigma;)</text>

            <path d="M 48 126 L 160 112 L 275 88 L 390 62 L 490 48" fill="none" class="svg-line-a-dash" stroke-width="2.5" marker-end="url(#dArrA)"/>
            <circle cx="160" cy="112" r="4.5" fill="var(--amber)"/>
            <circle cx="275" cy="88" r="4.5" fill="var(--amber)"/>
            <circle cx="390" cy="62" r="4.5" fill="var(--amber)"/>
            <text x="285" y="72" class="svg-sub">Small errors snowball &rarr; RMSE = 0.305</text>
            <text x="270" y="198" text-anchor="middle" class="svg-muted">Student only practiced on exact z*, never from drifted z&#770;!</text>

            <!-- Right Panel: With 2-Round NeDO DAgger -->
            <rect x="556" y="18" width="506" height="198" rx="9" class="svg-card-green"/>
            <text x="809" y="42" text-anchor="middle" class="svg-kicker-g">WITH 2-ROUND NEDO DAGGER: CONTRACTIVE PULL!</text>
            <line x1="586" y1="126" x2="1028" y2="126" class="svg-line-p" stroke-width="2.5" marker-end="url(#dArrP)"/>
            <text x="809" y="148" text-anchor="middle" class="svg-mono-sm">40-Step Teacher Lane z*(&sigma;)</text>

            <!-- Student steps that bounce right back onto the line -->
            <path d="M 586 126 L 690 102 L 795 123 L 905 110 L 1025 126" fill="none" class="svg-line-g" stroke-width="3" marker-end="url(#dArrG)"/>
            <circle cx="690" cy="102" r="5" fill="var(--green)"/>
            <circle cx="795" cy="123" r="5" fill="var(--green)"/>
            <circle cx="905" cy="110" r="5" fill="var(--green)"/>
            <path d="M 690 102 L 788 122" fill="none" class="svg-line-g" stroke-width="2"/>
            <text x="809" y="84" text-anchor="middle" class="svg-small-g">Step(sg(z&#770;&#8342;), sg(v_DiT(z&#770;&#8342;))) &rarr; z*(&sigma;&#8342;&#8330;&#8321;)</text>
            <text x="809" y="198" text-anchor="middle" class="svg-sub"><b>0 DiT Backprop!</b> Detached 1-step updates pull drift straight back onto z*.</text>
          </svg>
          <figcaption><b>Tutorial Fig. 3 &mdash; How DAgger Eliminates Exposure Bias:</b> By recording real student-visited states in <code>torch.no_grad()</code> and training detached single steps back onto <code>z*(&sigma;<sub>k+1</sub>)</code>, <code>NeDO-Solver v2</code> learns a self-correcting recovery habit without ever backpropagating through the 14B DiT.</figcaption>
        </figure>
      </section>

      <!-- CHAPTER 8: VGG-16, PATCH GRAM & INNER REFINER -->
      <section class="paper-sec" id="tut-ch8">
        <h3>8. VGG-16 Perceptual Sharpening, Local Patch Gram Matrices &amp; <code>NeDOLatentInnerRefiner</code></h3>
        <div class="primer-box">
          <b>Simplifying Primer &mdash; The Art Critic + 4 Hand-Polishing Strokes:</b>
          Comparing two videos by raw pixel subtraction (<b>MSE</b>) punishes a blade of grass that shifted by 1 pixel &mdash; so the AI plays it safe by <b>averaging grass into smooth green mush</b>.
          Instead, during Stage 4 we freeze <code>Solver_Hi</code> (locking global motion!) and ask a frozen <b>art critic (VGG-16)</b> to judge our decoded RGB crops across 4 layers:
          <code>relu1_2</code> (fine edges), <code>relu2_2</code> (fur &amp; grass), <code>relu3_3</code> (foliage &amp; spokes), <code>relu4_3</code> (whole object parts).
          <b>Then VGG-16 is thrown away after training &rarr; <code>0.00 ms</code> extra cost at generation time!</b>
        </div>

        <div class="two-col">
          <div class="sub-card">
            <h4>Worked Matrix Example: Local Patch Gram Matrix (<code>G = F &middot; F<sup>T</sup></code>)</h4>
            <p>Inside a small patch of 4 spatial locations, suppose VGG-16 has 3 texture filters: <b>Ch0 = Fur Strand</b>, <b>Ch1 = Shadow Line</b>, <b>Ch2 = Smooth Sky</b>. Its feature matrix <code>F</code> (shape <code>3&times;4</code>) is:</p>
            <div class="matrix-row">
              <div class="mat-box">
                <div class="mat-title">F (3 filters &times; 4 pixels)</div>
                <pre class="mat-pre">Fur:    [ 1  0  1  0 ]
Shadow: [ 1  0  1  0 ]
Sky:    [ 0  0  0  0 ]</pre>
              </div>
              <div class="mat-arrow">&rarr;<br><span>F&middot;F<sup>T</sup>/4</span></div>
              <div class="mat-box hl-mat">
                <div class="mat-title">Gram Matrix G (3&times;3)</div>
                <pre class="mat-pre">       Fur  Shd  Sky
Fur  [ 0.5  0.5  0.0 ]
Shd  [ 0.5  0.5  0.0 ]
Sky  [ 0.0  0.0  0.0 ]</pre>
              </div>
            </div>
            <p style="margin-top:8px"><b>Watch what happens if the fur shifts by 1 pixel</b> (<code>[0, 1, 0, 1]</code>): raw MSE explodes, <b>but the Gram matrix <code>G = F&middot;F<sup>T</sup>/4</code> is 100% IDENTICAL!</b>
            It measures <i>&ldquo;do fur strands and dark hair shadows co-occur with the same richness as the 40-step teacher?&rdquo;</i> &mdash; restoring crisp organic texture across the <b>entire frame</b>!</p>
          </div>

          <div class="sub-card">
            <h4><code>NeDOLatentInnerRefiner</code> (4 Fast Polishing Strokes &bull; <code>4.34 ms</code> &bull; 0 DiT Calls!)</h4>
            <p>
              Right after Step 8 finishes and produces <code>z&#770;<sub>0</sub></code>, we run a tiny <code>106K</code>-param
              <b>true original-NeDO inner-loop optimizer</b> for <code>K = 4</code> ultra-fast iterations (zero 14B DiT calls!):
            </p>
            <ol class="paper-list">
              <li>Defines an explicit anchor + temporal + detail energy: <code>G<sub>ref</sub>(z) = &frac12;||z&minus;z&#770;<sub>0</sub>||&sup2; + &lambda;<sub>t</sub>E<sub>temp</sub>(z) + &lambda;<sub>s</sub>E<sub>lap</sub>(z, z&#770;<sub>0</sub>)</code>.</li>
              <li>Computes the exact analytical gradient <code>g<sub>j</sub> = &nabla;<sub>z</sub>G<sub>ref</sub>(z<sub>j</sub>)</code> at each inner step <code>j = 0..3</code>.</li>
              <li>Feeds shared-RMS <code>h<sub>his</sub>=3</code> gradient history + global multiplicative scale + hard trust-region clamp (<code>&plusmn;0.85</code>) to polish micro-texture and remove temporal flicker in just <b>4.34 ms total</b>!</li>
            </ol>
          </div>
        </div>
      </section>

      <!-- CHAPTER 9: END-TO-END WALKTHROUGH -->
      <section class="paper-sec" id="tut-ch9">
        <h3>9. Putting It All Together: One Complete <code>480&times;832 (33f)</code> Video from Click to MP4</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Step</th>
                <th>Component</th>
                <th>Input &rarr; Output Shape</th>
                <th>Time (RTX 5090)</th>
                <th>What It Accomplishes</th>
              </tr>
            </thead>
            <tbody>
              <tr><td><b>1</b></td><td>16-ch VAE Encoder + UMT5-XXL</td><td>Start PNG + Prompt &rarr; <code>cond [1,20,9,60,104]</code></td><td><code>~0.4s</code></td><td>Encodes your Frame-0 photo &amp; text prompt into compact latent space</td></tr>
              <tr><td><b>2</b></td><td><code>LearnedSigmaSchedule</code></td><td>8 steps &rarr; <code>[1.0, 0.97, 0.933, 0.900, 0.811, 0.717, 0.572, 0.381, 0.0]</code></td><td><code>0.00 ms</code></td><td>Pins step 3 at <code>0.900</code> MoE boundary &amp; concentrates Low-Noise detail steps</td></tr>
              <tr class="hl"><td><b>3</b></td><td>Steps 0&ndash;2: High-Noise 14B FP8 + <code>Solver_Hi</code> (3.76M)</td><td><code>z [1,16,9,60,104]</code></td><td><code>15.4s</code> DiT + <code>15 ms</code> solver</td><td>Carves global scene layout, camera pan &amp; coherent subject trajectory</td></tr>
              <tr class="hl"><td><b>4</b></td><td>Steps 3&ndash;7: Low-Noise 14B FP8 + <code>Solver_Lo</code> (3.76M + 1-Bit Gate)</td><td><code>z [1,16,9,60,104]</code></td><td><code>25.6s</code> DiT + <code>25 ms</code> solver</td><td>Soft-resets handoff kink, uses DAgger recovery + VGG-16-trained detail weights</td></tr>
              <tr class="hl"><td><b>5</b></td><td><code>NeDOLatentInnerRefiner</code> (106K, K=4 iters)</td><td><code>z&#770;<sub>0</sub> &rarr; z<sub>0,final</sub></code></td><td><code>4.34 ms</code> (0 DiT!)</td><td>4 analytical-gradient NeDO inner polish steps for flicker-free micro-textures</td></tr>
              <tr><td><b>6</b></td><td>Frozen 16-ch VAE Decoder</td><td><code>[1,16,9,60,104] &rarr; [1,3,33,480,832]</code></td><td><code>~1.5s</code></td><td>Expands final latent back into a crisp 33-frame 480p RGB video!</td></tr>
            </tbody>
          </table>
        </div>
        <p class="note" style="margin-top:12px">
          <b>Total Acceleration:</b> <code>41.0s</code> DiT vs. <code>205.3s</code> Official 40-step FP8 UniPC (<b>5.0&times; fewer steps</b>)
          and vs. <code>~430s</code> BF16 40-step UniPC (<b>~10.5&times; total speedup</b>), with our entire <code>NeDO-Solver v2</code> + <code>InnerRefiner</code>
          accounting for just <b><code>0.11%</code></b> of total runtime!
        </p>
      </section>

      <!-- CHAPTER 10: VISUALIZING WHAT THE LEARNED SOLVER IS DOING -->
      <section class="paper-sec" id="tut-ch10">
        <h3>10. How Can We Visualize What the Learned Solver Is Actually Doing?</h3>
        <div class="primer-box">
          <b>Simplifying Primer &mdash; Looking Inside the &ldquo;Black Box&rdquo; with 4 X-Ray Lenses:</b>
          Because video latents live in <code>~900,000</code> dimensions, you can&rsquo;t plot them directly on paper.
          Instead, we project our <b>real trained solvers</b> onto 4 concrete visual X-rays on held-out video <code>gold-fish</code>:
          (1) a <b>2D PCA Latent Trajectory Map</b> showing the exact road from noise to clean video,
          (2) <b>Step-by-Step Distance to Teacher</b>,
          (3) <b>Real Velocity Curvature vs. <code>&sigma;</code></b> (exposing the MoE kink!), and
          (4) a <b>Spatial Correction Heatmap</b> showing <i>which pixels</i> the 3D ConvNeXt U-Net actively fixes!
        </div>

        <figure class="fig-box">
          <a href="/tutorial_solver_internals_viz.png" target="_blank">
            <img src="/tutorial_solver_internals_viz.png" alt="Real-data NeDO-Solver internals visualization" style="width:100%;border-radius:8px;display:block;" />
          </a>
          <figcaption>
            <b>Tutorial Fig. 4 &mdash; Real-Data X-Ray of Our Trained Solvers (Held-Out <code>gold-fish</code>):</b>
            <b>(1) Top-Left:</b> True 30-step Teacher path (green) curves smoothly; 6-step Euler (red) shoots off the tangent (<code>RMSE=0.223</code>); 6-step <code>NeDO-Omni v2</code> (blue) bends right back onto the green star (<code>RMSE=0.072</code>, <b>3.1&times; closer</b>!).
            <b>(2) Top-Right:</b> Euler&rsquo;s error explodes across the final cliff, while NeDO stays tight.
            <b>(3) Bottom-Left:</b> Real 40-step Wan2.2-A14B velocity curvature proves TWO spikes &mdash; a sharp kink right at the <code>&sigma;=0.900</code> MoE expert switch (red dashed) and a steep climb as <code>&sigma;&rarr;0</code>!
            <b>(4) Bottom-Right:</b> Spatial heatmap of <code>||v<sub>eff</sub> &minus; v<sub>cfg</sub>||</code> shows NeDO leaving the flat dark background alone while focusing its correction energy right on the moving goldfish and water ripples!
          </figcaption>
        </figure>

        <div class="two-col">
          <div class="sub-card">
            <h4>4 Practical Ways to Inspect Any Learned Solver</h4>
            <ol class="paper-list">
              <li><b>2D PCA Trajectory Plot:</b> Project <code>z<sub>0..N</sub></code> onto the Noise&rarr;Clean axis and the principal perpendicular curvature axis (Panel 1) to literally watch Euler overshoot and NeDO curve back.</li>
              <li><b>Spatial Correction Heatmap (<code>||v<sub>eff</sub> &minus; v<sub>cfg</sub>||</code>):</b> Average correction magnitude over latent channels at each <code>(y, x)</code> pixel (Panel 4) to confirm the 3D U-Net targets moving subjects &amp; fine textures rather than adding uniform noise.</li>
            </ol>
          </div>
          <div class="sub-card">
            <h4>Telemetry &amp; Diagnostic Plots Already Built in This Suite</h4>
            <ol class="paper-list" start="3">
              <li><b>Stepwise Scale &amp; Lipschitz Telemetry:</b> Plot <code>s<sub>global</sub>(k)</code>, <code>s<sub>local</sub>(k)</code>, <code>||corr||/||v<sub>base</sub>||</code>, and perturbation gain <code>||&Delta;v<sub>eff</sub>||/||&Delta;v<sub>cfg</sub>||</code> (see <code>wan22_a14b_fp8_v2_veff_stability.png</code> &mdash; this caught Wan2.2&rsquo;s <code>s<sub>global</sub>&rarr;0.15</code> clamp!).</li>
              <li><b>Spectral Density &amp; Pruning Curve:</b> Measure SVD effective rank and zero-out 30&ndash;90% of weights (see <code>nedo_solvers_density_effectiveness.png</code>) to see which layers carry real signal.</li>
            </ol>
          </div>
        </div>
      </section>

      <!-- CHAPTER 11: HOW WE MEASURE LOSS & VALIDATE IT WORKS -->
      <section class="paper-sec" id="tut-ch11">
        <h3>11. How Do We Measure Loss &amp; How Do We Validate That the Solver Actually Works?</h3>
        <div class="primer-box">
          <b>Simplifying Primer &mdash; Grading a Driver on Both the GPS Track AND Passenger Comfort:</b>
          If you only grade a driver on <i>&ldquo;did you reach the parking lot?&rdquo;</i> (endpoint MSE), they might cut across lawns and hit potholes along the way.
          Instead, we grade <code>NeDO-Solver</code> across <b>three complementary loss stages</b> (matching every intermediate checkpoint, recovering from real off-road mistakes via DAgger, and grading final RGB crispness through VGG-16) &mdash; and then prove it works through a <b>5-layer zero-leak validation ladder</b>.
        </div>

        <div class="two-col">
          <div class="sub-card">
            <h4>A. Exact Loss Functions Across Stages 2, 3 &amp; 4</h4>
            <ol class="paper-list">
              <li>
                <b>Stage 2 &mdash; Offline Multi-Grid Trajectory Loss:</b><br>
                <code>L<sub>offline</sub> = (1/N)&sum;<sub>k</sub> w<sub>k</sub>&middot;MSE(z<sub>k+1</sub>, z*<sub>k+1</sub>) + 0.70&middot;MSE(z<sub>cum,N</sub>, z*<sub>N</sub>) + 0.14&middot;L<sub>grad3D</sub></code><br>
                &bull; <i>Step weight</i> <code>w<sub>k</sub> = 1/(h<sub>k</sub> + 0.04)</code> prevents tiny early steps from being drowned out by huge late steps.<br>
                &bull; <i>Cumulative endpoint</i> <code>z<sub>cum,N</sub></code> stops small step errors from compounding.<br>
                &bull; <i>3D gradient L1</i> (<code>&nabla;<sub>x</sub>, &nabla;<sub>y</sub>, &nabla;<sub>t</sub></code>) protects spatial edges and prevents frame-to-frame flicker.
              </li>
              <li>
                <b>Stage 3 &mdash; On-Policy DAgger Loss (0 DiT Backprop):</b><br>
                Roll out the live student with <code>torch.no_grad()</code> to record real student states <code>z&#770;<sub>k</sub></code> and exact frozen DiT velocities <code>v<sub>DiT</sub>(z&#770;<sub>k</sub>)</code>, then apply the exact same trajectory loss with detached inputs <code>sg(z&#770;<sub>k</sub>)</code> &rarr; teaches the solver to <b>pull mistakes back onto the teacher road</b>!
              </li>
              <li>
                <b>Stage 4 &mdash; Frozen VAE + VGG-16 + Local Patch Gram Loss:</b><br>
                <code>L<sub>sharp</sub> = 1.0&middot;L<sub>lat</sub> + 0.35&middot;[L<sub>VGG-feat</sub>(RGB, RGB*) + &beta;&middot;L<sub>PatchGram</sub>(RGB, RGB*)]</code><br>
                Backpropagates only through the frozen VAE decoder on random spatial crops to sharpen fur, foliage, and water without touching <code>Solver_Hi</code>&rsquo;s motion!
              </li>
            </ol>
          </div>

          <div class="sub-card">
            <h4>B. Our 5-Layer Validation Ladder (Zero Cheating, Zero Leakage!)</h4>
            <ol class="paper-list">
              <li><b>Layer 1 &mdash; Exact Zero-Init Euler Identity Test:</b> Before step 1 of training, verify <code>max|NeDO(z) &minus; Euler(z)| &le; 1e-6</code> (proves any gain comes strictly from learning, never from hidden hardcoded tricks).</li>
              <li><b>Layer 2 &mdash; Strictly Disjoint Train / Val / Unseen Test Split:</b> Automated <code>assert seq not in TEST_CASES</code> guarantees all <b>6 DAVIS test scenes</b> (<code>dog</code>, <code>bmx-trees</code>, <code>camel</code>, <code>car-roundabout</code>, <code>parkour</code>, <code>surf</code>) and <b>6 T2VA prompts</b> are <b>100% unseen</b> across Stages 1&ndash;4.</li>
              <li><b>Layer 3 &mdash; Multi-Metric Quantitative Evaluation:</b> Compare head-to-head against <code>UniPC</code> &amp; <code>Euler</code> at identical step budgets (4, 6, 8, 10 steps) on <b>Video Latent RMSE</b>, <b>Audio RMSE</b>, <b>Pixel PSNR (dB)</b>, <b>SSIM</b>, <b>All/Late Laplacian Sharpness</b>, and <b>Temporal L1</b>.</li>
              <li><b>Layer 4 &mdash; Causal Counterfactual &amp; Ablation Checks:</b> Flip the 1-bit gate bit counterfactually (verifying active boundary damping), ablate <code>NoGate</code> vs. <code>Gate</code>, <code>Offline</code> vs. <code>DAgger</code> vs. <code>FULL</code>, <code>Part 1</code> vs. <code>Part 2</code> vs. <code>BottleneckAttn</code>, and run CPU stability + pruning curves.</li>
              <li><b>Layer 5 &mdash; Zero-Shot Higher Resolution &amp; 2.4&times; Visual Zoom Inspection:</b> Train at <code>352&times;640 / 384&times;640 (17f)</code>, evaluate zero-shot at <code>480&times;832 (33f)</code> and <code>512&times;896 (22f)</code>, and visually inspect 2.4&times; detail crops &amp; side-by-side animated GIFs!</li>
            </ol>
          </div>
        </div>
      </section>
    </article>
    """
