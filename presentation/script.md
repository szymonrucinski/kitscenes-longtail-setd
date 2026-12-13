# Read-aloud script: Set-D method video

Total about 3 minutes (478 words, about 3 minutes at 150 words a minute). Times are per slide. Every number is on the slide and in CHECK.md. Advance with the right arrow or space. The mark " / " shows a short pause for breath.

## 01 · Training-free. 2nd place. (about 0:18)

Hi everyone. I am Szymon Ruciński, PhD student at ETH Zurich and CSEM, Team Sound and Vision. / Let me walk you through our training-free method for the KITScenes LongTail challenge, which got second place. / We did not train anything. We used only off-the-shelf models.

## 02 · Six cameras must tell one story (about 0:31)

Let me first explain the task. For 400 rare driving scenes, we predict five seconds for six cameras, plus one planned trajectory. / The problem is that the six cameras must show one consistent drive. / So why do the cameras disagree? The reason is that each camera is generated separately. In real video, the yaw of front and rear has a correlation of about 0.9. In our first package, it was only 0.03 to 0.08 (our local measurement).

## 03 · Regenerate the camera that disagrees (about 0:40)

So our first idea is to regenerate only the camera that disagrees. / In our earlier Set-C, we regenerated side and rear clips that were too slow, and 413 of those 416 clips are still in Set-D. / In Set-D, we regenerated front and rear clips where the yaw disagrees, but not Night scenes. / Why does this work? We lock three clean latent frames of the real past, so the new clip starts from the real scene and continues smoothly. / On our local proxy, failing scenes dropped from 236 to 134. This is local and optimistic, because the same proxy chose the scenes.

## 04 · Quality gate: a new clip is never worse (about 0:33)

You might ask: what if the regenerated clip looks worse? / Our second idea is a quality gate, because quality ranks first. We score the new clip and the old clip with OneAlign, at one frame per second and on all frames. We keep the new clip only if its quality does not drop. / Why does it work? A worse clip is never accepted. / Of 460 generated clips, 319 passed the gate, and 292 clips are truly changed. / Official PQ stayed at 100.00.

## 05 · Pick the plan with the best expected MMS (about 0:35)

Our third idea is the planned trajectory, because MMS scores it. / For each scene, we take eight plans from a pretrained planner and add one from our simple kinematic planner. / How do we choose? Each candidate gets a weighted expected MMS score against the other plans, with the kinematic plan weighted 1.5. We pick the candidate with the best expected MMS score. / Why does it work? The pick follows the MMS score itself. / Set-C and Set-D use the same 400 trajectories, so MMS is 5.81 for both.

## 06 · EMC×MMS rises to 3.640: 2nd place (about 0:14)

Now, the results. / The trajectories are the same, so the whole gain from 2.880 to 3.640 comes from the videos: EMC goes from 0.50 to 0.63, in the rounded official figures. / That is second place.

## 07 · Three ideas, no training at all (about 0:21)

In other words: three ideas, no training at all. / First, we regenerate the camera that disagrees. / Second, we never accept a clip that looks worse. / Third, we pick the plan with the best expected MMS score. / Thank you for watching, and I would also like to thank the organisers for this challenge.
