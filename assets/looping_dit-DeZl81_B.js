import{d as e,f as t,m as n,p as r}from"./src-D6lPEr18.js";import{t as i}from"./PageShell-CwxfUv3y.js";import{t as a}from"./katex.min-BjO6B8my.js";var o=n(r(),1),s=t(),c=function(e,t,n){for(var r=n,i=0,a=e.length;r<t.length;){var o=t[r];if(i<=0&&t.slice(r,r+a)===e)return r;o===`\\`?r++:o===`{`?i++:o===`}`&&i--,r++}return-1},l=function(e){return e.replace(/[-/\\^$*+?.()|[\]{}]/g,`\\$&`)},u=/^\\begin{/,d=function(e,t){for(var n,r=[],i=RegExp(`(`+t.map(e=>l(e.left)).join(`|`)+`)`);n=e.search(i),n!==-1;){n>0&&(r.push({type:`text`,data:e.slice(0,n)}),e=e.slice(n));var a=t.findIndex(t=>e.startsWith(t.left));if(n=c(t[a].right,e,t[a].left.length),n===-1)break;var o=e.slice(0,n+t[a].right.length),s=u.test(o)?o:e.slice(t[a].left.length,n);r.push({type:`math`,data:s,rawData:o,display:t[a].display}),e=e.slice(n+t[a].right.length)}return e!==``&&r.push({type:`text`,data:e}),r},f=function(e,t){var n=d(e,t.delimiters);if(n.length===1&&n[0].type===`text`)return null;for(var r=document.createDocumentFragment(),i=0;i<n.length;i++)if(n[i].type===`text`)r.appendChild(document.createTextNode(n[i].data));else{var o=document.createElement(`span`),s=n[i].data;t.displayMode=n[i].display;try{t.preProcess&&(s=t.preProcess(s)),a.render(s,o,t)}catch(e){if(!(e instanceof a.ParseError))throw e;t.errorCallback("KaTeX auto-render: Failed to parse `"+n[i].data+"` with ",e),r.appendChild(document.createTextNode(n[i].rawData));continue}r.appendChild(o)}return r},p=function(e,t){for(var n=function(n){var i=e.childNodes[n];if(i.nodeType===3){for(var a=i.textContent??``,o=i.nextSibling,s=0;o&&o.nodeType===Node.TEXT_NODE;)a+=o.textContent??``,o=o.nextSibling,s++;var c=f(a,t);if(c){for(var l=0;l<s;l++)i.nextSibling.remove();n+=c.childNodes.length-1,e.replaceChild(c,i)}else n+=s}else if(i.nodeType===1){var u=` `+i.className+` `;!t.ignoredTags.has(i.nodeName.toLowerCase())&&t.ignoredClasses.every(e=>!u.includes(` `+e+` `))&&p(i,t)}r=n},r=0;r<e.childNodes.length;r++)n(r)},m=function(e,t){if(!e)throw Error(`No element provided to render`);var n={};Object.assign(n,t),n.delimiters=n.delimiters||[{left:`$$`,right:`$$`,display:!0},{left:`\\(`,right:`\\)`,display:!1},{left:`\\begin{equation}`,right:`\\end{equation}`,display:!0},{left:`\\begin{align}`,right:`\\end{align}`,display:!0},{left:`\\begin{alignat}`,right:`\\end{alignat}`,display:!0},{left:`\\begin{gather}`,right:`\\end{gather}`,display:!0},{left:`\\begin{CD}`,right:`\\end{CD}`,display:!0},{left:`\\[`,right:`\\]`,display:!0}],n.ignoredTags=new Set(t?.ignoredTags||[`script`,`noscript`,`style`,`textarea`,`pre`,`code`,`option`]),n.ignoredClasses=n.ignoredClasses||[],n.errorCallback=n.errorCallback||console.error,n.macros=n.macros||{},p(e,n)},h={title:`Looping in Diffusion Transformers: Disentangling Memorization Capacity from Computation`,author:`Yusheng Zhao`,date:`November 2026`,toc:[{id:`findings`,level:2,name:`Findings`},{id:`related`,level:2,name:`Related work and motivation`},{id:`memorization-capacity`,level:3,name:`Memorization capacity`},{id:`cellular-automata-and-logical-depth`,level:3,name:`Cellular automata and logical depth`},{id:`looped-transformers`,level:3,name:`Looped Transformers`},{id:`method`,level:2,name:`Method`},{id:`diffusion-transformer-and-rectified-flow`,level:3,name:`Diffusion Transformer and rectified flow`},{id:`naive-looping-in-a-dit`,level:3,name:`Naive looping in a DiT`},{id:`three-datasets`,level:3,name:`Three datasets`},{id:`measuring-memorized-bits`,level:3,name:`Measuring memorized bits`},{id:`the-metric-mathph49x`,level:3,name:`The metric <span class="math">$\\lambda$</span>`},{id:`experiments`,level:2,name:`Experiments`},{id:`exp1`,level:3,name:`Experiment 1: Does looping help on natural images?`},{id:`exp2`,level:3,name:`Experiment 2: Does looping add memorization capacity?`},{id:`exp3`,level:3,name:`Experiment 3: Does looping add computation?`},{id:`naive-looping-locks-the-loop-count`,level:3,name:`Naive looping locks the loop count`},{id:`next`,level:2,name:`What comes next`},{id:`citation`,level:2,name:`Citation`},{id:`references`,level:2,name:`References`}],html:`<h2 id="findings">Findings</h2>
<p><strong>Looping adds computation, not memorization capacity.</strong> I implemented naive looping in a Diffusion Transformer and tested it on three kinds of <span class="math">$32\\times32$</span> images.</p>
<p>Throughout, <strong>CxKy</strong> denotes a DiT whose <span class="math">$x$</span> weight-tied core blocks are looped <span class="math">$y$</span> times between a prelude block and a coda block. <span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span> is the baseline, <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> loops the same single block eight times, and <span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span> replaces those eight loops with eight untied blocks.</p>
<figure><img loading="lazy" alt="Overview of the three findings" src="/notes/looping-dit/assets/overview.png" /></figure>
<ul>
<li><strong>(a) Looping improves generation, but less than adding parameters.</strong> With the same parameters, eight loops lower Fashion-MNIST FID from 3.6 to 2.1, while the same depth as untied blocks lowers it to 1.3. Across datasets looping recovers 39–56% of the gain from untied blocks (<a href="#exp1">Experiment 1</a>).</li>
<li><strong>(b) Looping adds no memory.</strong> <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> stores 1.44 Mbit of random images, no more than <span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span> (1.65 Mbit). <span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span>, with three times the parameters, stores 5.91 Mbit (<a href="#exp2">Experiment 2</a>).</li>
<li><strong>(c) Looping adds computation, up to a limit.</strong> On Rule 30 it matches untied blocks at <span class="math">$T=4$</span> and recovers part of the gap at <span class="math">$T=6$</span>–<span class="math">$8$</span>. At <span class="math">$T\\ge 12$</span> every model falls to random guessing, and looping cannot help (<a href="#exp3">Experiment 3</a>).</li>
</ul>
<figure><img loading="lazy" alt="Rule 30 sampling trajectories of C1K1, C1K8 and C8K1" src="/notes/looping-dit/assets/rule30_sampling.gif" /><figcaption>Rule 30 with <span class="math">$T=4$</span>: the three models denoise the same noise into six samples (not selected). The last frame marks wrong cells in red: <span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span> gets five of six rows wrong, <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> and <span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span> one each.</figcaption></figure>
<h2 id="related">Related work and motivation</h2>
<p>A <strong>looped Transformer</strong> applies the same block several times in sequence, so its depth grows while its parameter count stays fixed (<a href="https://arxiv.org/abs/1807.03819" target="_blank" rel="noreferrer">Dehghani et al. 2019</a>). Looped Diffusion Transformers improve image generation at a fixed parameter count: in Fig. 1, the same weights render the requested text correctly only after four loops (<a href="https://arxiv.org/abs/2609.40305" target="_blank" rel="noreferrer">Chng et al. 2026</a>).</p>
<figure><img loading="lazy" alt="Looped DiT, Figure 1" src="/notes/looping-dit/assets/fig01_looped_dit_chng2026.png" /><figcaption>Fig. 1. A looped DiT scores higher on text-to-image reasoning benchmarks with fewer parameters than InternVL-U, and renders text correctly only after four loops. (Image source: <a href="https://arxiv.org/abs/2609.40305" target="_blank" rel="noreferrer">Chng et al. 2026</a>)</figcaption></figure>
<p>A looped model has the same parameters but more depth, so the gain could come from either. Parameters bound how much a network can store; depth bounds how many sequential steps it can compute. This post asks which of the two looping adds to a diffusion model. I implemented naive looping in a pixel-space DiT and compared three models on data that need only storage, only computation, or both.</p>
<h3 id="memorization-capacity">Memorization capacity</h3>
<p><a href="https://arxiv.org/abs/2505.24832" target="_blank" rel="noreferrer">Morris et al. (2025)</a> measure how much a language model can store by training GPT models on uniformly random bit strings. Nothing in such data can be generalized, so everything the model learns is memorized. They count <strong>memorized bits</strong> as the entropy of a string minus its code length under the model. Memorized bits grow with the dataset and then plateau at a level set by model size, about 3.6 bits per parameter (Fig. 2).</p>
<figure><img loading="lazy" alt="Morris et al., Figures 1 and 2" src="/notes/looping-dit/assets/fig02_morris2025.png" /><figcaption>Fig. 2. Memorized bits against training-set size. Left: GPT models trained on uniformly random data plateau at their capacity, about 3.6 bits per parameter. Right: on text, memorization falls once the model starts to generalize. (Image source: <a href="https://arxiv.org/abs/2505.24832" target="_blank" rel="noreferrer">Morris et al. 2025</a>)</figcaption></figure>
<h3 id="cellular-automata-and-logical-depth">Cellular automata and logical depth</h3>
<p>An elementary cellular automaton updates a row of binary cells with a fixed rule over each cell and its two neighbours. Rule 30 sets each new cell to left XOR (centre OR right); its patterns look random but are fully determined by the seed row. In Bennett's terms it has high <strong>logical depth</strong>: a short description that takes many sequential steps to unfold. <a href="https://arxiv.org/abs/2412.01417" target="_blank" rel="noreferrer">Burtsev (2024)</a> shows that Transformers struggle to predict such automata many steps ahead without the intermediate rows (Fig. 3).</p>
<figure><img loading="lazy" alt="Burtsev, Figure 1" src="/notes/looping-dit/assets/fig03_burtsev2024.png" /><figcaption>Fig. 3. (A) Orbits of elementary cellular automata, width <span class="math">$W$</span> across and time <span class="math">$t$</span> down; the first rows (red box) are the model input. (B) The prediction tasks: next state, next <span class="math">$k$</span> states, state plus rule, and state given the rule. (Image source: <a href="https://arxiv.org/abs/2412.01417" target="_blank" rel="noreferrer">Burtsev 2024</a>)</figcaption></figure>
<h3 id="looped-transformers">Looped Transformers</h3>
<p>The <a href="https://arxiv.org/abs/1807.03819" target="_blank" rel="noreferrer">Universal Transformer</a> shares one block across depth. Looped Transformers can emulate programs (<a href="https://arxiv.org/abs/2301.13196" target="_blank" rel="noreferrer">Giannou et al. 2023</a>) and match deeper models on reasoning tasks but not on perplexity (<a href="https://arxiv.org/abs/2502.17416" target="_blank" rel="noreferrer">Saunshi et al. 2025</a>). In language models, <span class="math">$r$</span> loops are worth about <span class="math">$r^{0.46}$</span> untied blocks (<a href="https://arxiv.org/abs/2604.21106" target="_blank" rel="noreferrer">Schwethelm et al. 2026</a>). Looped DiTs (<a href="https://arxiv.org/abs/2609.40305" target="_blank" rel="noreferrer">Chng et al. 2026</a>; <a href="https://arxiv.org/abs/2610.05538" target="_blank" rel="noreferrer">Derakhshani et al. 2026</a>) win at equal parameters and lose at equal compute.</p>
<h2 id="method">Method</h2>
<h3 id="diffusion-transformer-and-rectified-flow">Diffusion Transformer and rectified flow</h3>
<p>The <strong>Diffusion Transformer</strong> (DiT; <a href="https://arxiv.org/abs/2212.09748" target="_blank" rel="noreferrer">Peebles &amp; Xie 2023</a>) splits a noisy image into patches, processes the tokens with Transformer blocks conditioned on the timestep and class through adaptive layer norm (adaLN), and decodes the output back to image space (Fig. 4).</p>
<figure><img loading="lazy" alt="DiT, Figure 3" src="/notes/looping-dit/assets/fig04_dit_peebles2023.png" /><figcaption>Fig. 4. The DiT architecture and the DiT block with adaLN-Zero conditioning. (Image source: <a href="https://arxiv.org/abs/2212.09748" target="_blank" rel="noreferrer">Peebles &amp; Xie 2023</a>)</figcaption></figure>
<p>I train it with <strong>rectified flow</strong> (<a href="https://arxiv.org/abs/2209.03003" target="_blank" rel="noreferrer">Liu et al. 2022</a>). An image <span class="math">$x$</span> and Gaussian noise <span class="math">$\\varepsilon$</span> are mixed along a straight line,</p>
<div class="math-display">$$
x_t = (1-t)\\,x + t\\,\\varepsilon, \\qquad t \\sim \\mathrm{sigmoid}(\\mathcal{N}(0,1)),
$$</div>
<p>and the network predicts the velocity <span class="math">$\\varepsilon - x$</span> with a mean-squared loss. Sampling starts from noise at <span class="math">$t=1$</span> and takes Euler steps back to <span class="math">$t=0$</span>. Each step is one full forward pass.</p>
<h3 id="naive-looping-in-a-dit">Naive looping in a DiT</h3>
<p>The model is a small pixel-space DiT: a conv stem, <span class="math">$2\\times2$</span> patches into 256 tokens of width 128, Transformer blocks with 4 heads, and a linear head that outputs the velocity. I split its blocks into a prelude block, <strong><span class="math">$C$</span> weight-tied core blocks looped <span class="math">$K$</span> times</strong>, and a coda block, written <strong>CxKy</strong> (Fig. 5). The looping is naive: no loop-index embedding, no input injection, and the same fixed <span class="math">$K$</span> in training and sampling. The timestep and class condition every block in every loop through adaLN.</p>
<figure><img loading="lazy" alt="The looped DiT pipeline on a CIFAR-10 image" src="/notes/looping-dit/assets/fig05_looped_dit_pipeline.png" /><figcaption>Fig. 5. The looped DiT pipeline on a CIFAR-10 test image, run by the trained <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> model. Top: one training step. Noise is mixed into the image at <span class="math">$t=0.5$</span>, the noisy image is cut into <span class="math">$2\\times2$</span> patches, and the tokens pass through the prelude, <span class="math">$K$</span> loops of the shared core and the coda. The network outputs a velocity <span class="math">$\\hat v$</span>, and <span class="math">$\\hat x = x_t - t\\,\\hat v$</span> is its estimate of the clean image. Bottom: sampling runs 50 Euler steps from pure noise, and every step is a full network pass with all <span class="math">$K=8$</span> loops. Only the core is looped: <span class="math">$C$</span> sets the parameter count and <span class="math">$K$</span> the compute.</figcaption></figure>
<p>Three models carry the comparison:</p>
<div class="table-wrap"><table>
<thead>
<tr>
<th>Model</th>
<th>Parameters</th>
<th>Block runs per forward pass</th>
<th>Matched to</th>
</tr>
</thead>
<tbody>
<tr>
<td><span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span></td>
<td>1.31M</td>
<td>3</td>
<td>baseline</td>
</tr>
<tr>
<td><span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span></td>
<td>1.31M</td>
<td>10</td>
<td>parameters of <span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span></td>
</tr>
<tr>
<td><span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span></td>
<td>3.85M</td>
<td>10</td>
<td>compute of <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span></td>
</tr>
</tbody>
</table></div>
<p>All models use Adam with learning rate <span class="math">$5\\times10^{-4}$</span>, batch 256, and an exponential moving average of the weights (decay 0.999) for evaluation.</p>
<h3 id="three-datasets">Three datasets</h3>
<p>Each dataset is a <span class="math">$32\\times32$</span> image generation task chosen to need storage, computation, or both. Fig. 6 shows examples of each.</p>
<figure><img loading="lazy" alt="The three datasets" src="/notes/looping-dit/assets/fig06_datasets.png" /><figcaption>Fig. 6. The three datasets. (a) Real MNIST, Fashion-MNIST and CIFAR-10 images. (b) Uniformly random images. (c) Rule 30 with <span class="math">$T=4$</span>: the seed row evolves through three hidden rows to the target row; each training image shows the seed in its top half and the target in its bottom half.</figcaption></figure>
<ul>
<li><strong>Natural images</strong> (MNIST, Fashion-MNIST, CIFAR-10, class-conditional) need both. The score is the held-out flow loss: the training loss on test images at ten fixed noise levels with fixed noise.</li>
<li><strong>Uniformly random images</strong> need only storage. Every sub-pixel is uniform on 0–255, so an image carries exactly <span class="math">$3072\\times 8 = 24{,}576$</span> bits and nothing can be generalized. The training set has <span class="math">$N=64$</span> to 1024 images.</li>
<li><strong>Rule 30 images</strong> need only computation. The top half shows a random 32-cell seed row, the bottom half the row <span class="math">$T$</span> steps later. The <span class="math">$T-1$</span> rows in between are hidden. A fresh seed is drawn for every sample, so only the rule can be learned. The score is the fraction of generated cells that agree with the rule applied to the generated seed (random guessing gives 50%).</li>
</ul>
<h3 id="measuring-memorized-bits">Measuring memorized bits</h3>
<p>Following Morris et al., the memorized bits of a training image <span class="math">$k$</span> are its entropy minus its code length under the model:</p>
<div class="math-display">$$
\\mathrm{mem}_\\theta(k) = H(k) - L_\\theta(k), \\qquad L_\\theta(k) = -\\log_2 P_\\theta(k),
$$</div>
<p>where <span class="math">$H(k) = 24{,}576$</span> bits. The model defines a density over continuous images, so I first dequantize each image with uniform noise:</p>
<div class="math-display">$$
y = \\frac{2(k+u)}{256} - 1, \\qquad u \\sim \\mathcal{U}[0,1)^{3072}.
$$</div>
<p>Jensen's inequality bounds the code length of the discrete image by the density of its dequantized version, which gives a lower bound on memorized bits:</p>
<div class="math-display">$$
L_\\theta(k) \\le \\mathbb{E}_u\\!\\left[-\\log_2 p_\\theta(y)\\right] + 3072\\log_2 128 \\quad\\Longrightarrow\\quad \\mathrm{mem}_\\theta(k) \\ge 3072 + \\mathbb{E}_u\\!\\left[\\log_2 p_\\theta(y)\\right].
$$</div>
<p>The density comes from the probability-flow ODE, integrated from the image at <span class="math">$t=0$</span> to noise at <span class="math">$t=1$</span>:</p>
<div class="math-display">$$
\\frac{dx_t}{dt} = v_\\theta(x_t, t), \\qquad x_0 = y,
$$</div>
<div class="math-display">$$
\\ln p_\\theta(y) = \\ln \\mathcal{N}(x_1; 0, I) + \\int_0^1 \\nabla \\cdot v_\\theta(x_t, t)\\, dt,
$$</div>
<p>with RK4 in 32 steps and a Hutchinson estimate of the divergence (<a href="https://arxiv.org/abs/2011.13456" target="_blank" rel="noreferrer">Song et al. 2021</a>; <a href="https://arxiv.org/abs/1810.01367" target="_blank" rel="noreferrer">Grathwohl et al. 2019</a>). The diffusion ELBO of the same network (<a href="https://arxiv.org/abs/2107.00630" target="_blank" rel="noreferrer">Kingma et al. 2021</a>) gives a second, cheaper bound, used to detect convergence. Both are lower bounds on memorized bits. Capacity is the maximum over <span class="math">$N$</span> of the total over the training set. On training images the ODE estimate gives about +11,000 bits each; on unseen random images about −23,000 bits, so positive values come only from training data.</p>
<h3 id="the-metric-mathph49x">The metric <span class="math">$\\lambda$</span></h3>
<p>With <span class="math">$\\mathcal{R}$</span> an error (held-out loss, negative memorized bits, or the fraction of wrong cells),</p>
<div class="math-display">$$
\\lambda = \\frac{\\mathcal{R}_{\\mathrm{<span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span>}} - \\mathcal{R}_{\\mathrm{<span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span>}}}{\\mathcal{R}_{\\mathrm{<span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span>}} - \\mathcal{R}_{\\mathrm{<span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span>}}},
$$</div>
<p>the fraction of the gain from untied blocks that looping recovers without extra parameters. <span class="math">$\\lambda=0$</span> means looping is useless, and <span class="math">$\\lambda=1$</span> means it matches untied blocks.</p>
<h2 id="experiments">Experiments</h2>
<h3 id="exp1">Experiment 1: Does looping help on natural images?</h3>
<p><strong>Looping one block recovers a third to a half of the gain from adding untied blocks: <span class="math">$\\lambda = 0.56$</span> on MNIST, 0.44 on Fashion-MNIST and 0.39 on CIFAR-10.</strong></p>
<p><strong>Setup:</strong></p>
<ul>
<li><strong>Models:</strong> <span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span>, <span class="term" tabindex="0" data-tip="1 core block, looped 2 times, between a prelude and a coda block. 4 block runs per forward pass, 1.31M parameters.">C1K2</span>, <span class="term" tabindex="0" data-tip="1 core block, looped 4 times, between a prelude and a coda block. 6 block runs per forward pass, 1.31M parameters.">C1K4</span>, <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> (loop one block) against <span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span>, <span class="term" tabindex="0" data-tip="2 untied core blocks, each run once, between a prelude and a coda block. 4 block runs per forward pass.">C2K1</span>, <span class="term" tabindex="0" data-tip="4 untied core blocks, each run once, between a prelude and a coda block. 6 block runs per forward pass.">C4K1</span>, <span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span> (add untied blocks); <span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span>, <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> and <span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span> only on CIFAR-10.</li>
<li><strong>Training:</strong> until the held-out loss improves by less than 0.1% over 20k steps (at least 20k, at most 200k steps); 3 seeds per model.</li>
<li><strong>Score:</strong> held-out flow loss; FID on 10,000 samples with 50 sampling steps (LeNet features on MNIST and Fashion-MNIST, Inception via clean-fid on CIFAR-10).</li>
</ul>
<div class="table-wrap"><table>
<thead>
<tr>
<th>Dataset</th>
<th><span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span> loss</th>
<th><span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> loss</th>
<th><span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span> loss</th>
<th><span class="math">$\\lambda$</span></th>
</tr>
</thead>
<tbody>
<tr>
<td>MNIST</td>
<td>0.10217</td>
<td>0.10001</td>
<td><strong>0.09829</strong></td>
<td>0.56</td>
</tr>
<tr>
<td>Fashion-MNIST</td>
<td>0.12859</td>
<td>0.12528</td>
<td><strong>0.12114</strong></td>
<td>0.44</td>
</tr>
<tr>
<td>CIFAR-10</td>
<td>0.18174</td>
<td>0.17964</td>
<td><strong>0.17639</strong></td>
<td>0.39</td>
</tr>
</tbody>
</table></div>
<figure><img loading="lazy" alt="Held-out loss against block runs" src="/notes/looping-dit/assets/fig07_natural_loss.png" /><figcaption>Fig. 7. Held-out loss against block runs per forward pass. Looping one block (red) lowers the loss but stays above adding untied blocks (blue). Mean of 3 seeds; seed-to-seed standard deviations are below 0.0003.</figcaption></figure>
<p>The samples follow the loss. With the same noise, FID on Fashion-MNIST goes from 3.6 (<span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span>) to 2.1 (<span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span>) to 1.3 (<span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span>), and on CIFAR-10 from 31.7 to 25.6 to 18.3. Sampling the same <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> network with fewer loops than it was trained with degrades it quickly: FID 2.1 at <span class="math">$K=8$</span>, 7.2 at <span class="math">$K=6$</span>, 39 at <span class="math">$K=4$</span> and 273 at <span class="math">$K=1$</span> (Fig. 8).</p>
<figure><img loading="lazy" alt="Fashion-MNIST samples" src="/notes/looping-dit/assets/fig08_fashion_samples.png" /><figcaption>Fig. 8. Fashion-MNIST samples from the same noise (top), and the same <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> network sampled with 1, 2, 4 and 6 loops (bottom).</figcaption></figure>
<p>Looping clearly does work, and at equal compute untied blocks still win on every dataset. Natural images need both storage and computation, so this experiment cannot say which part looping recovers. The next two experiments separate them.</p>
<h3 id="exp2">Experiment 2: Does looping add memorization capacity?</h3>
<p><strong>No. With the same parameters, <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> never memorizes more random images than <span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span>, while <span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span>, with three times the parameters, stores about four times more (<span class="math">$\\lambda \\approx 0$</span>).</strong></p>
<p><strong>Setup:</strong></p>
<ul>
<li><strong>Data:</strong> <span class="math">$N = 64, 128, 256, 512$</span> and 1024 uniformly random <span class="math">$3\\times32\\times32$</span> images, 24,576 bits each.</li>
<li><strong>Training:</strong> until the ELBO-based memorization stops improving (window 100k steps, tolerance 2%), 200k to 600k steps; one seed.</li>
<li><strong>Score:</strong> memorized bits from the probability-flow ODE, the maximum over saved checkpoints; capacity is the maximum over <span class="math">$N$</span>.</li>
</ul>
<div class="table-wrap"><table>
<thead>
<tr>
<th>Model</th>
<th>Parameters</th>
<th>Capacity</th>
<th>Bits per parameter</th>
</tr>
</thead>
<tbody>
<tr>
<td><span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span></td>
<td>1.31M</td>
<td>1.65 Mbit</td>
<td>1.26</td>
</tr>
<tr>
<td><span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span></td>
<td>1.31M</td>
<td>1.44 Mbit</td>
<td>1.10</td>
</tr>
<tr>
<td><span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span></td>
<td>3.85M</td>
<td><strong>5.91 Mbit</strong></td>
<td><strong>1.53</strong></td>
</tr>
</tbody>
</table></div>
<figure><img loading="lazy" alt="Memorized bits against N" src="/notes/looping-dit/assets/fig09_capacity.png" /><figcaption>Fig. 9. Memorized bits against the number of random training images <span class="math">$N$</span>.</figcaption></figure>
<p>Eight passes through the same block do not let 1.31M parameters store more images. The same holds when the models restore noisy training images: noised to <span class="math">$t=0.4$</span> and predicted in one step, training images come back at about 25 dB from both <span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span> and <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> and at about 45 dB from <span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span>, while an unseen random image stays at 11–13 dB for all three (Fig. 10).</p>
<figure><img loading="lazy" alt="Restoration error maps" src="/notes/looping-dit/assets/fig10_restoration.png" /><figcaption>Fig. 10. Training images (<span class="math">$N=256$</span>) noised to <span class="math">$t=0.4$</span> and restored in one step by each model; darker means larger error. The rightmost column is an unseen image.</figcaption></figure>
<p>Capacity follows the parameter count. Memorized bits fall at the largest <span class="math">$N$</span> instead of plateauing as in Fig. 2; those runs are the least converged, and the claim rests on the comparison between models at equal <span class="math">$N$</span>.</p>
<h3 id="exp3">Experiment 3: Does looping add computation?</h3>
<p><strong>Yes, when the task needs few sequential steps. At <span class="math">$T=4$</span> hidden steps <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> learns Rule 30 as well as <span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span> (<span class="math">$\\lambda = 1.02$</span>). At <span class="math">$T=6$</span> and 8 it recovers part of the gain. At <span class="math">$T\\ge 12$</span> no model learns the task.</strong></p>
<p><strong>Setup:</strong></p>
<ul>
<li><strong>Data:</strong> Rule 30 images with <span class="math">$T = 4, 6, 8, 12$</span> and 16; a fresh seed for every training sample.</li>
<li><strong>Training:</strong> constant learning rate, 100k steps (300k for <span class="math">$T=8$</span>); one seed.</li>
<li><strong>Score:</strong> cell accuracy of 1,000 generated images with 50 sampling steps; random guessing gives 50%.</li>
</ul>
<div class="table-wrap"><table>
<thead>
<tr>
<th>Hidden steps <span class="math">$T$</span></th>
<th><span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span></th>
<th><span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span></th>
<th><span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span></th>
<th><span class="math">$\\lambda$</span></th>
</tr>
</thead>
<tbody>
<tr>
<td>4</td>
<td>90.7%</td>
<td><strong>98.6%</strong></td>
<td>98.4%</td>
<td>1.02</td>
</tr>
<tr>
<td>6</td>
<td>66.7%</td>
<td>73.2%</td>
<td><strong>86.9%</strong></td>
<td>0.32</td>
</tr>
<tr>
<td>8</td>
<td>64.9%</td>
<td>74.3%</td>
<td><strong>82.7%</strong></td>
<td>0.52</td>
</tr>
<tr>
<td>12</td>
<td>49.8%</td>
<td>50.1%</td>
<td>50.0%</td>
<td>—</td>
</tr>
<tr>
<td>16</td>
<td>49.8%</td>
<td>49.8%</td>
<td>49.8%</td>
<td>—</td>
</tr>
</tbody>
</table></div>
<p>Cell accuracy at the end of training, all models compared at the same step (100k; 300k for <span class="math">$T=8$</span>). The <span class="math">$T=6$</span> runs were still improving.</p>
<figure><img loading="lazy" alt="Rule 30 training curves" src="/notes/looping-dit/assets/fig11_rule30_curves.png" /><figcaption>Fig. 11. Cell accuracy on Rule 30 during training, one panel per number of hidden steps <span class="math">$T$</span>.</figcaption></figure>
<p><span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span> and <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> have identical parameters, so they could store the same lookup table; the gap between them at <span class="math">$T=4$</span> comes from depth. The errors are visible sample by sample. Among the first eight samples of each model, without selection, <span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span> makes errors in seven, <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> in one and <span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span> in two (Fig. 12). Over 1,000 samples, the fraction of rows that are entirely correct is 16% for <span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span>, 76% for <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> and 74% for <span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span>.</p>
<figure><img loading="lazy" alt="Rule 30 samples" src="/notes/looping-dit/assets/fig12_rule30_samples.png" /><figcaption>Fig. 12. The first eight Rule 30 samples of each model at <span class="math">$T=4$</span>. In each pair, the top row is the generated seed and the bottom row the generated state; red marks a wrong cell.</figcaption></figure>
<h4 id="additional-experiment-can-more-sampling-steps-replace-looping">Additional experiment: Can more sampling steps replace looping?</h4>
<p><strong>No.</strong> A diffusion model already iterates once per sampling step, so I sampled the <span class="math">$T=4$</span> models with 1 to 256 Euler steps without retraining. More steps help <span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span>, from 75.8% at 4 steps to 91.6% at 256, but it levels off 7 points below <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span> at 98.9% (Fig. 13).</p>
<figure><img loading="lazy" alt="Accuracy against sampling steps" src="/notes/looping-dit/assets/fig13_sampling_steps.png" /><figcaption>Fig. 13. Cell accuracy against the number of sampling steps at <span class="math">$T=4$</span>.</figcaption></figure>
<p>At equal compute the gap is larger:</p>
<div class="table-wrap"><table>
<thead>
<tr>
<th>Model</th>
<th>Sampling steps</th>
<th>Block runs per image</th>
<th>Cell accuracy</th>
</tr>
</thead>
<tbody>
<tr>
<td><span class="term" tabindex="0" data-tip="1 core block, run once, between a prelude and a coda block. 3 block runs per forward pass, 1.31M parameters.">C1K1</span></td>
<td>256</td>
<td>768</td>
<td>91.6%</td>
</tr>
<tr>
<td><span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span></td>
<td>8</td>
<td><strong>80</strong></td>
<td><strong>93.7%</strong></td>
</tr>
<tr>
<td><span class="term" tabindex="0" data-tip="8 untied core blocks, each run once, between a prelude and a coda block. 10 block runs per forward pass, 3.85M parameters.">C8K1</span></td>
<td>8</td>
<td>80</td>
<td>93.1%</td>
</tr>
</tbody>
</table></div>
<p>Iterating over noise levels refines a sample, but it does not supply the sequential computation inside one network evaluation.</p>
<h3 id="naive-looping-locks-the-loop-count">Naive looping locks the loop count</h3>
<p><strong>A looped DiT trained with a fixed <span class="math">$K$</span> works only at that <span class="math">$K$</span>. Sampling <span class="math">$K$</span> at random during training plus input injection removes the lock.</strong></p>
<p>I trained <span class="term" tabindex="0" data-tip="2 core blocks, looped 4 times, between a prelude and a coda block. 10 block runs per forward pass.">C2K4</span> (two core blocks, four loops) with four recipes and sampled it with 1 to 16 loops (Fig. 14). Trained naively, FID is good only at <span class="math">$K=4$</span> and grows by one to two orders of magnitude in both directions. On CIFAR-10 it goes from 23.4 at <span class="math">$K=4$</span> to 130.6 at <span class="math">$K=1$</span> and 240.6 at <span class="math">$K=16$</span>. Random <span class="math">$K$</span> during training, or deep supervision on every loop, fixes fewer loops but not more. Random <span class="math">$K$</span> with <strong>input injection</strong>, which feeds the prelude output into every loop, stays flat: 25.2 at <span class="math">$K=4$</span> and 24.5 at <span class="math">$K=16$</span>.</p>
<figure><img loading="lazy" alt="FID against inference loops" src="/notes/looping-dit/assets/fig14_loop_lock.png" /><figcaption>Fig. 14. FID against the loop count at sampling, for <span class="term" tabindex="0" data-tip="2 core blocks, looped 4 times, between a prelude and a coda block. 10 block runs per forward pass.">C2K4</span> trained with four loops under four recipes.</figcaption></figure>
<figure><img loading="lazy" alt="The same C1K8 network sampled with K = 1 to 8 loops" src="/notes/looping-dit/assets/loop_lock_fashion.gif" /><figcaption>The same lock on Fashion-MNIST: <span class="term" tabindex="0" data-tip="1 core block, looped 8 times, between a prelude and a coda block. 10 block runs per forward pass, 1.31M parameters.">C1K8</span>, trained with <span class="math">$K=8$</span>, sampled with <span class="math">$K = 1, 2, 3, 4, 6$</span> and 8 loops.</figcaption></figure>
<p>The naive model learns a computation that is correct only after exactly <span class="math">$K$</span> steps, rather than an iteration that converges.</p>
<h2 id="next">What comes next</h2>
<ul>
<li><strong>Scale.</strong> All models here have 1.3M to 3.9M parameters and generate <span class="math">$32\\times32$</span> pixels. Two directions matter most:<ul>
<li><strong>Larger, latent-space looped DiTs.</strong> The main open question is whether the same split holds for models such as the one in Fig. 1, with looping supplying computation and parameters supplying memorization capacity.</li>
<li><strong>Width of the shared block.</strong> <span class="math">$\\lambda$</span> falls as the task gets harder: 1.02 at <span class="math">$T=4$</span> and about 0.4 at <span class="math">$T=6$</span>–<span class="math">$8$</span> on Rule 30, and 0.56, 0.44, 0.39 from MNIST to CIFAR-10. If one shared block limits how much each loop can do, a wider core should raise <span class="math">$\\lambda$</span>. Only width 128 has been run.</li>
</ul>
</li>
<li><strong>More cellular automata.</strong> Rules 90 (additive), 110 (universal) and 184 (traffic, conserves the number of 1s) at <span class="math">$T=4$</span> are running, to test whether the <span class="math">$T=4$</span> result is specific to Rule 30.</li>
</ul>
<h2 id="citation">Citation</h2>
<p>If you find this post useful or inspiring, please cite it as:</p>
<blockquote>
<p>Zhao, Yusheng. "Looping in Diffusion Transformers: Disentangling Memorization Capacity from Computation." Blog post, Nov 2026. <a href="https://yushengzh.github.io/notes/looping-dit.html" target="_blank" rel="noreferrer">https://yushengzh.github.io/notes/looping-dit.html</a></p>
</blockquote>
<pre><code class="language-bibtex">@misc{zhao2026loopingdit,
  title  = {Looping in Diffusion Transformers: Disentangling Memorization Capacity from Computation},
  author = {Zhao, Yusheng},
  year   = {2026},
  month  = {Nov},
  howpublished = {Blog post},
  note   = {\\url{https://yushengzh.github.io/notes/looping-dit.html}}
}
</code></pre>
<h2 id="references">References</h2>
<ol>
<li>Burtsev, M. "Learning Elementary Cellular Automata with Transformers." arXiv:2412.01417, 2024.</li>
<li>Chng, Y. X., T. Chen, W. Tong, et al. "Looped Diffusion Transformer." arXiv:2609.40305, 2026.</li>
<li>Dehghani, M., S. Gouws, O. Vinyals, et al. "Universal Transformers." arXiv:1807.03819, 2019.</li>
<li>Derakhshani, M. M., P. M. P. Curvo, G. J. Burghouts, et al. "LiFT: Loop Flow Transformers." arXiv:2610.05538, 2026.</li>
<li>Giannou, A., S. Rajput, J. Sohn, et al. "Looped Transformers as Programmable Computers." arXiv:2301.13196, 2023.</li>
<li>Grathwohl, W., R. T. Q. Chen, J. Bettencourt, et al. "FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models." arXiv:1810.01367, 2019.</li>
<li>Kingma, D. P., T. Salimans, B. Poole, et al. "Variational Diffusion Models." arXiv:2107.00630, 2021.</li>
<li>Liu, X., C. Gong, Q. Liu. "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow." arXiv:2209.03003, 2022.</li>
<li>Morris, J. X., C. Sitawarin, C. Guo, et al. "How much can language models memorize?" arXiv:2505.24832, 2025.</li>
<li>Peebles, W., S. Xie. "Scalable Diffusion Models with Transformers." arXiv:2212.09748, 2023.</li>
<li>Saunshi, N., N. Dikkala, Z. Li, et al. "Reasoning with Latent Thoughts: On the Power of Looped Transformers." arXiv:2502.17416, 2025.</li>
<li>Schwethelm, K., D. Rueckert, G. Kaissis. "How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models." arXiv:2604.21106, 2026.</li>
<li>Song, Y., J. Sohl-Dickstein, D. P. Kingma, et al. "Score-Based Generative Modeling through Stochastic Differential Equations." arXiv:2011.13456, 2021.</li>
</ol>`},g=e();function _(){let e=(0,o.useRef)(null),t=(0,o.useRef)(null),[n,r]=(0,o.useState)(null);return(0,o.useEffect)(()=>{let t=e.current;if(!t)return;let n=e=>{let t=e.target.closest?.(`.term`);if(!t)return;let n=t.getBoundingClientRect(),i=n.top<90;r({name:t.textContent,text:t.dataset.tip,x:Math.min(Math.max(n.left+n.width/2,160),window.innerWidth-160),y:i?n.bottom+8:n.top-8,below:i})},i=e=>{e.target.closest?.(`.term`)&&r(null)},a=()=>r(null);return t.addEventListener(`mouseover`,n),t.addEventListener(`focusin`,n),t.addEventListener(`mouseout`,i),t.addEventListener(`focusout`,i),window.addEventListener(`scroll`,a,{passive:!0}),()=>{t.removeEventListener(`mouseover`,n),t.removeEventListener(`focusin`,n),t.removeEventListener(`mouseout`,i),t.removeEventListener(`focusout`,i),window.removeEventListener(`scroll`,a)}},[]),(0,o.useEffect)(()=>{for(let n of[e.current,t.current])n&&m(n,{delimiters:[{left:`$$`,right:`$$`,display:!0},{left:`$`,right:`$`,display:!1}],throwOnError:!1})},[]),(0,g.jsx)(i,{page:`notes`,className:`type-article`,children:(0,g.jsxs)(`article`,{className:`mx-auto max-w-[44rem]`,children:[(0,g.jsxs)(`header`,{className:`animate-rise`,children:[(0,g.jsx)(`p`,{className:`font-sans text-[14px] font-medium text-gray-500`,children:`In progress`}),(0,g.jsx)(`h1`,{className:`mt-4 font-serif text-[30px] font-semibold leading-[1.15] tracking-[-0.015em] text-ink sm:text-[40px]`,children:h.title}),(0,g.jsxs)(`p`,{className:`mt-5 flex flex-wrap gap-x-5 gap-y-1 font-sans text-[15px]`,children:[(0,g.jsx)(`span`,{className:`font-semibold text-ink`,children:h.author}),(0,g.jsx)(`span`,{className:`text-gray-500`,children:h.date})]})]}),(0,g.jsxs)(`nav`,{ref:t,"aria-label":`Contents`,className:`mt-9 border-y border-black/[0.08] py-4 font-sans`,children:[(0,g.jsx)(`p`,{className:`text-[13px] font-semibold text-gray-500`,children:`Contents`}),(0,g.jsx)(`ol`,{className:`mt-2 grid gap-x-8 text-[14px] leading-snug sm:grid-cols-2`,children:h.toc.filter(e=>e.level===2).map((e,t)=>(0,g.jsx)(`li`,{className:`py-1`,children:(0,g.jsxs)(`a`,{href:`#${e.id}`,className:`flex gap-2.5 text-ink hover:underline`,children:[(0,g.jsx)(`span`,{className:`w-5 shrink-0 font-mono text-[12px] text-gray-400`,children:String(t+1).padStart(2,`0`)}),(0,g.jsx)(`span`,{dangerouslySetInnerHTML:{__html:e.name}})]})},e.id))})]}),(0,g.jsx)(`div`,{ref:e,className:`post-body animate-rise-late mt-6`,dangerouslySetInnerHTML:{__html:h.html}}),n&&(0,g.jsxs)(`div`,{role:`tooltip`,className:`term-tip`,style:{left:n.x,top:n.y,transform:`translate(-50%, ${n.below?`0`:`-100%`})`},children:[(0,g.jsx)(`b`,{children:n.name}),`: `,n.text]}),(0,g.jsx)(`p`,{className:`mt-16 font-sans text-[14px]`,children:(0,g.jsx)(`a`,{href:`/notes.html`,className:`text-gray-500 underline decoration-gray-300 underline-offset-4 hover:text-ink`,children:`← All notes`})})]})})}(0,s.createRoot)(document.getElementById(`root`)).render((0,g.jsx)(o.StrictMode,{children:(0,g.jsx)(_,{})}));