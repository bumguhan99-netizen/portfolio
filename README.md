# Beomgu Han · Korean OCR and applied AI

[한국어](README.ko.md) · [Detailed experiments in Korean](EXPERIMENTS.ko.md) · [Models on Hugging Face](https://huggingface.co/Beeam9)

I train Korean OCR models and test them in applications. In a bill-splitting app, a faster setting cut OCR time by **about 44%** but shortened “티라미수” (tiramisu) to “티라.” The total still matched, but how would diners know which item to claim? We held back the change.

## MoguMogu · Splitting a dinner bill by item

At a class dinner, people who skipped the alcohol or beef still paid an equal share. A teammate and I designed a way to check each item’s price and quantity, then select who shared it. Testers wanted to pay from the bill summary, so we added KakaoTalk transfers and personal QR codes. A small group of registered users is testing the app internally.

I fine-tuned the [PP-OCRv5 receipt recognizer](https://huggingface.co/Beeam9/ko-receipt-ppocrv5-rec), wrote the GPT prompts and measured response times. My teammate built and deployed the app and server. We ran FastAPI in Docker on our own Windows PC. Receipt photos stayed on our server. GPT received only the recognized text to correct likely misreadings in context and list food before drinks.

<details>
<summary>How a receipt becomes a shared bill</summary>

```mermaid
flowchart TD
    A[Receipt photo] --> B[Our server finds text with PP-OCRv6]
    B --> C[Receipt PP-OCRv5 reads each line]
    C -->|Text only| D[GPT extracts items and prices]
    D --> E[Server checks amounts and totals]
    E --> F[Diners select who shared each item]
    F --> G[Bill summary and payment options]
```

</details>

### Would faster OCR make dinner bills easier to split?

I sent the same 18 receipts through four configurations on December 6, 2026. **Grouping lines and waiting for GPT took longer than OCR on all 72 requests.** Lowering the detector’s long-edge limit cut median server time by about half a second.

| Detector limit · default GPT effort | Median OCR | Median server time | All item names matched V0 |
| --- | ---: | ---: | ---: |
| V0 · 1,600 px | 1,491 ms | 5,295.5 ms | Baseline |
| V3 · 960 px | 841.5 ms | 4,791.5 ms | 15 of 18 receipts |

**Decision.** OCR time fell **43.56%** and server time fell **9.52%**. Amounts and totals matched V0 on all 18 receipts, but three had different item names. Both settings returned zero items for one sideways receipt. Agreement with V0 can hide shared mistakes. Before switching, I’d compare names and amounts against labeled receipts and count the corrections diners make.

**Cost.** I estimated **USD 6.14 per 1,000 GPT calls** from 36 separate usage records. This assumes a similar token mix and excludes server costs.

<details>
<summary>Reproduce the timing and cost calculations</summary>

Each configuration ran once per receipt, sequentially, with CPU OCR. Each median averages the ninth and tenth sorted values. The timing records include item counts. The name and amount comparisons come from a separate review of the outputs.

The usage records cover 50,216 input and 9,924 output tokens. At [GPT-6.2 Sol standard rates](https://developers.openai.com/api/docs/models/gpt-6.2-sol), the estimate is USD 0.121958 for input plus USD 0.099240 for output, or **USD 0.221198 for 36 calls**. These records have no receipt mapping and cannot establish the bill for the 72 timed requests.

Run `python benchmarks/verify.py` with Python 3.9+ to check all four configurations and the per-call estimates offline.

</details>

[72 timing records](benchmarks/mogumogu-timing.csv) · [36 usage records](benchmarks/mogumogu-costs.csv) · [Verification script](benchmarks/verify.py)

### How well did the receipt model read individual lines?

In a separate **line recognition** experiment on 1,304 crops from 57 receipts, my R2 checkpoint transcribed **1,008 lines exactly**, up from 812 with the original model. Character error rate (CER) fell from 7.61% to 3.57%. I compared several candidates on those receipts, so I reserved a separate final test set for my next project.

## General Korean OCR · Choosing between Small and Tiny

The receipt model struggled with street signs. I trained two PP-OCRv6 recognizers for general Korean text. At a fixed training budget, replacing 15% of the training mix with synthetic lines cut Small’s symbol error rate from 33.42% to 0% on the mixed-text validation subset. On the syllable validation set, CER rose from 59.45% to 61.05%. Extending the training budget from 500,000 to 1.5 million image exposures brought it down to 4.00%.

| Recognizer | Exact lines · 9,102-line test | Median CPU time · 200-line sample |
| --- | ---: | ---: |
| Official Korean PP-OCRv5 | 52.71% | 14.28 ms |
| [PP-OCRv6 Small](https://huggingface.co/Beeam9/korean-ppocrv6-small-rec) | **94.25%** | 11.19 ms |
| [PP-OCRv6 Tiny](https://huggingface.co/Beeam9/korean-ppocrv6-tiny-rec) | 86.04% | **3.91 ms** |

The held-out test excluded receipts. I timed cropped lines separately using Paddle, four CPU threads, FP32 and batch size one. I’d choose **Small** for exact transcription and **Tiny** for a tighter CPU budget. On a separate 1,339-line receipt comparison, the specialist v5 had lower CER than Small (2.37% vs. 7.62%). MoguMogu uses a v6 **detector** and the v5 **recognizer**. Neither general recognizer runs in the app.

<details>
<summary>Try Small on one line with ONNX Runtime</summary>

In a fresh Python 3.11 environment, run the following commands. The example prints `공급가액 12,345원`. Replace the final path with your own cropped line.

```sh
python -m pip install "huggingface_hub>=0.36,<2" onnxruntime==1.23.2 numpy==1.26.4 opencv-python-headless==4.11.0.86 PyYAML
hf download Beeam9/korean-ppocrv6-small-rec model.onnx inference.yml recognize_onnx.py examples/line.png --local-dir ocr-small
python ocr-small/recognize_onnx.py ocr-small ocr-small/examples/line.png
```

For each of the three exported recognizers, ONNX and Paddle produced identical strings on 880/880 crops, including shared errors. The sample included 256 receipt lines from previously used validation receipts.

</details>

[Code and training results](https://github.com/bumguhan99-netizen/korean-ppocrv6-rec) · [Benchmark CSVs](https://github.com/bumguhan99-netizen/korean-ppocrv6-rec/tree/main/benchmarks) · [Technical report in Korean](https://github.com/bumguhan99-netizen/korean-ppocrv6-rec/blob/main/PORTFOLIO.md)

## Visual question answering · When does an ensemble help?

I placed **7th nationwide in the individual round** of the SSAFY fine-tuning challenge. In the team round, I logged 76 experiments and analyses over nine days. I used QLoRA to fine-tune a 9B vision-language model on Korean multiple-choice questions. On 673 development questions, it corrected 16 mistakes the 8B model made and missed nine questions the 8B got right. Since each model caught errors the other missed, I tested them together.

An 8B + 9B ensemble scored 95.978% on Kaggle Public. A later team candidate scored **96.097% on Kaggle Public**. On 11 of the 13 development questions that all nine candidates missed, they picked the same wrong answer. Changing vote weights alone could never recover those answers.

## Explaining OCR to other developers

I explained OCR and visual question answering to about 20 classmates. Consider the dinner receipt. OCR transcribes each line. A visual question answering model can use the same image to answer “Which dessert did we order?”

One developer uses my OCR work to extract text from book pages for a personal project. I haven’t confirmed which model version they use.
