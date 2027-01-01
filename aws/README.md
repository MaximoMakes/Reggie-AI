# Reggie on Amazon EC2

**Single-GPU preview · 0.1.0**  
Run a short fine-tuning experiment on a private Reggie family checkpoint. The worker trains the last one to four decoder blocks and final layer norm. It saves only those updated tensors and their new AdamW state. Keep the original job to reconstruct the model.

| Profile | Parameters | Context | Default trainable parameters |
|---|---:|---:|---:|
| Reggie Midget | 91,912,577 | 1,024 | 12,598,272 |
| Reggie Manz | 809,897,345 | 1,024 | 12,598,272 |

The public download contains source and tests. You need your own verified FG4 family snapshot and licensed examples to train. This experiment starts a new optimizer at step zero. It leaves the desktop course, source model, tokenizer and copy head unchanged. It uses direct greedy decoding. Output directories are research results for this worker and cannot be selected in desktop Chat.

## 1. Check the software before renting a GPU

From the repository root, use an environment with Python 3.9 or newer, NumPy and PyTorch 2.6 or newer. Install the [PyTorch build for your platform](https://pytorch.org/get-started/locally/). The worker imports the existing [Foundry network](../foundry-asahi/engine/network.py) and tokenizer. Keep the two directories together.

~~~sh
python aws/reggie.py doctor --device cpu
python aws/test_preview.py
~~~

These offline checks need no weights, credentials or AWS account. They exercise attention, label masking, validation, time limits, pause and resume, damaged files and simulated S3 transfers. A real Midget snapshot matched the desktop model's CPU scores at all 21 positions of a test prompt. A local RTX 3080 trial completed 32 updates with BF16, resumed to 40 and reopened the result on CPU. These are compatibility tests. The short GPU trial scored 0 of 4 on its development sample both before and after training. Manz has a parameter layout check only. EC2 and live S3 transfers still need a field test.

## 2. Prepare a private job on the source computer

Use a completed generation folder containing `resume.pt`, `resume.json` and `verified.json` with schema `reggie-family-train-v1`. Keep it outside this repository. The worker checks the original SHA-256, architecture, tokenizer, stream, counters and parameter shapes. A standalone inference export does not contain this information.

Create separate UTF-8 training and development JSONL files with one question and answer per line. For example, a training line could be

~~~json
{"question":"We planned to meet on Monday. Move it to Friday. Which day was the original plan?","answer":"Monday"}
~~~

Use different questions for development. The packer rejects duplicate prompts, empty splits, additional fields and overlong records. It adds the User and Reggie labels. Only answer tokens and the end marker contribute to the loss. For follow-ups, include earlier visible turns in the question text. Review the examples for overlap in meaning and remove personal information.

~~~sh
python aws/reggie.py pack --checkpoint /private/generation --train /private/train.jsonl --dev /private/dev.jsonl --out /private/job.pt
~~~

Keep the printed SHA-256 separately. **The job contains private model weights and recoverable examples.** Share it only with a machine you control. Only load trusted checkpoints. A matching digest confirms that bytes match a trusted copy.

## 3. Use one existing EC2 instance

The worker does not provision infrastructure. Pick an x86-64 NVIDIA instance such as a g6e.xlarge with a [PyTorch GPU Deep Learning AMI](https://docs.aws.amazon.com/dlami/latest/devguide/aws-deep-learning-x86-gpu-pytorch-2.10-ubuntu-24-04.html). Use an encrypted EBS working volume with room for the base job and every saved generation. Confirm availability, quota, credit eligibility and cost before starting. No service ports are needed for this CLI.

Transfer the same code revision and private job to the machine. Choose either a private file transfer or the optional S3 instructions below. In a Bash session on the instance, set the digest printed on the source machine.

~~~sh
source /opt/pytorch/bin/activate
python aws/reggie.py doctor
export JOB="$HOME/reggie-private/job.pt"
export SHA="replace-with-the-64-character-job-digest"
python aws/reggie.py check --job "$JOB" --sha256 "$SHA"
~~~

The device check runs forward and backward attention in BF16. A missing CUDA device or unsupported BF16 stops the command. Use `--device cpu` explicitly for offline work.

## 4. Run a short trial

~~~sh
python aws/reggie.py train --job "$JOB" --sha256 "$SHA" --output "$HOME/reggie-private/trial1" --steps 100 --minutes 15 --save-every 50 --layers 1 --batch 1 --lr 0.000005
~~~

The worker scores the first eight development examples before training. The final evaluation uses the same prompts, a 40-token generation limit, the exact answer tokens and an end marker. Use `--dev-count` to increase the sample. Training follows a seeded shuffle on each pass. Watch the JSON lines for targets per second, loss, cumulative step and checkpoint receipts.

**Time and cost.** The time limit is a soft deadline checked between updates. Loading, saving, transfers and final checks can add time. The script never stops the EC2 instance. Stopping the process alone leaves compute charges running. Plan an independent stop time, copy back the results, and [stop the instance](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/Stop_Start.html) when finished. EBS and S3 storage can still incur charges.

**Space.** Each saved generation uses roughly 145 MiB per trained block with AdamW. The worker checks the worst-case disk requirement up front. Increase `--save-every` to retain fewer checkpoints. Use a new directory for each invocation.

## 5. Stop, resume and inspect answers

Create a file named `PAUSE` inside the active output directory or send SIGINT or SIGTERM. The worker finishes the current step and saves if progress has changed. A sudden instance loss can discard unsaved work. Only use finished step directories containing both files. Ignore incomplete `.writing-*` directories. The last committed directory is listed in the log, and a normal exit also writes `summary.json`.

For example, after step 100 use a fresh output folder, the original job and an absolute target of 200. Keep the same code, PyTorch version, device type, layer count, batch size, learning rate, development count and seed. Each invocation has its own time limit.

~~~sh
export RESULT="$HOME/reggie-private/trial1/step-000000100"
python aws/reggie.py train --job "$JOB" --sha256 "$SHA" --resume "$RESULT" --output "$HOME/reggie-private/trial2" --steps 200 --minutes 15 --save-every 50
python aws/reggie.py evaluate --job "$JOB" --sha256 "$SHA" --dev-count 64
python aws/reggie.py evaluate --job "$JOB" --sha256 "$SHA" --result "$RESULT" --dev-count 64
python aws/reggie.py answer --job "$JOB" --sha256 "$SHA" --result "$RESULT" --question "What is the difference between a pond and a lake?"
~~~

Replace the example step with one that actually finished. Compare the same prompt with and without `--result`. Check for lost skills and repeated or incomplete answers before keeping a candidate. CPU evaluation after copying the result home is supported. Exact GPU replay across different hardware is unverified.

## Optional private S3 transfer

Install a recent `boto3` with S3 conditional writes for these commands. Use a private bucket in the same Region, enable Block Public Access and attach a narrowly scoped [instance role](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/AmazonS3.html). Grant read access to the chosen input object and write access to a new result prefix. A machine restoring results needs read access to those objects. Keep credentials outside jobs and source files.

After placing the private input object in your bucket, download it on EC2. Use the original job digest. Choose a new destination file.

~~~sh
python aws/storage.py fetch-job s3://your-private-bucket/input/job.pt "$JOB" --sha256 "$SHA"
~~~

To back up each checkpoint, append `--s3-output s3://your-private-bucket/trials/run01` to the training command. Each save uploads the state first, then the receipt. Both writes carry a SHA-256 and refuse to overwrite an existing key. Record the printed receipt digest separately. A failed upload stops training after the local save. Retry a complete local generation under a fresh prefix.

~~~sh
python aws/storage.py backup-result s3://your-private-bucket/trials/retry01 "$RESULT"
python aws/storage.py fetch-result s3://your-private-bucket/trials/retry01/step-000000100 "$HOME/reggie-private/restored" --sha256 "replace-with-the-receipt-digest"
~~~

Recovery checks the receipt digest and the state digest before exposing the downloaded folder. Keep the original job, code revision, receipt digest and both result files. Verify with `check --result` before removing any temporary cloud copies.
