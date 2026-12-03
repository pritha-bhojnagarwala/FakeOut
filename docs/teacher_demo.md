# Presenting FakeOut to a teacher

## A five-minute demonstration

**Opening,30seconds:** “FakeOut is my deepfake-detection research project. I am
testing whether evidence from facial appearance, changes over time, image
frequency patterns and facial movement can improve detection together. Today
I can demonstrate the working facial-appearance branch and its interface.”

**Show the pipeline,30seconds:** Video→sampled frames→YuNet faces→224×224 RGB
crops→ResNet18→sample scores→video assessment. Explain that pretrained face
detection locates faces; the separately trained spatial classifier assesses
manipulation. Finding a face is not finding a deepfake.

**Live demonstration,2minutes:** Start `bash mac/demo.sh` and open
http://127.0.0.1:8765. Choose the original demo video and analyze it. Point to
the plain-language assessment, play the video and click a checked moment. Then
repeat with the manipulated example. Explain that the chart shows sampled
facial assessments; the unsampled frames were not analyzed. Do not describe the
chart as a trained temporal model. Download the analysis JSON and show that the
timestamps and result match the interface. Finally show the no-face example:
it must return “Unable to assess” rather than force a real/fake label.

These are known demonstration videos used in earlier evaluation. Their
successful demonstration is not a new accuracy estimate. The teacher can also
try another supported video, for which the result can be wrong.

**Evidence,1minute:** In the project documentation, distinguish the completed
small experiment from the ongoing full-data experiment. The completed spatial
model got65 of80 videos correct on20 fresh source groups:81.25% accuracy,
ROC-AUC.8825, six false positives and nine missed manipulations. Source-related
originals and manipulated copies were kept together. Explain why counting
random frames as independent test examples would inflate apparent evidence.
Do not claim this is the accuracy of the still-training all-method model.

**Research judgment,1minute:** Describe the first full-data warmup honestly:
ordinary accuracy80.4% but balanced accuracy55.4%, because fake videos outnumber
real ones and real videos were often falsely flagged. This is a useful example
of why accuracy alone is insufficient. End with the remaining milestones:
finish spatial training/evaluation, then track consistent faces, build temporal
sequences, compare a small GRU with averaging, and add the other branches and
fusion progressively.

## Likely questions

- **“Is this definitely fake?”** No. It is an automated model assessment. Raw
  scores are not calibrated probabilities or proof.
- **“Did you train the face detector?”** No. YuNet is a pretrained OpenCV model.
  The spatial classifier is the branch trained in this project from ImageNet
  ResNet18 weights with FF++ labels.
- **“Do all four branches work?”** No. The interface marks unavailable analyses
  clearly; it does not fill them with placeholder scores.
- **“Why two compression qualities?”** They let us study how compression changes
  detection. Results need to be reported separately, not only pooled.
- **“Why are faces or frames missed?”** Occlusion, scale and motion can reduce
  usable evidence. Detection failure and classification error are different.
- **“What is the next experiment?”** Broader spatial stress tests, then
  identity-consistent tracking and temporal comparison against averaging.

## Before presenting

Verify the local app and demo videos once on the presentation machine. Keep
the Mac plugged in and awake. Have real screenshots and previously saved JSON
available if live inference is slow. Label saved results as previous runs;
do not pretend they are newly computed. The interface itself keeps training
details out of the main user flow; methodology belongs in your presentation.
