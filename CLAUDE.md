# Quantunlearn Project

## Overview
Reproducibility study + extension of "Catastrophic Failure of LLM Unlearning via Quantization" (Zhang et al., ICLR 2025).

## Key Paper
- Post-training quantization (4-bit) restores "forgotten" knowledge in unlearned LLMs (21% → 83% knowledge retention)
- Tests 6 unlearning methods: GA, GA+GDR, GA+KLR, NPO, NPO+GDR, NPO+KLR
- 3 quantization techniques: RTN, GPTQ, AWQ
- Proposes SURE (Saliency-Based Unlearning with Large Learning Rate) as mitigation
- Original codebase: https://github.com/zzwjames/FailureLLMUnlearning

## Extension
Replace SURE's gradient-norm saliency maps with influence-function-guided layer selection (LayerIF framework, Askari et al. 2025). Uses DataInf approximation for efficient IF computation.

## Proposal
- ACL format, 2 pages (excl. references)
- Located at: `proposal/latex/acl_latex.tex`
- Bibliography: `proposal/latex/custom.bib`
- Style files: `proposal/latex/acl.sty`, `proposal/latex/acl_natbib.bst`

## Datasets & Models
- MUSE benchmark BOOKS dataset (Harry Potter forget set, FanWiki retain set)
- Base model: ICLM-7B (Shi et al., 2023)

## Hardware
- 4× NVIDIA RTX Pro 6000 Blackwell GPUs (96 GB VRAM each)

## Author
- Sudharshan Balaji, University of South Florida (sudharshanbalaji@usf.edu)
