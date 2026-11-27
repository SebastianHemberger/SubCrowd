# Datasets and where they come from

The 15 crowdsourcing datasets of the paper (Table I), the paper each was first published with, and where our copy comes from. Counts are computed from the files in `data/`.

**Name** is the name the paper and the code use. **Folder** is where the files are. **Used in** lists the paper's tables and figures.

## Binary datasets

| Name | Folder | Task | Questions | Workers | Labels | Original paper | Our copy | Used in |
|---|---|---|---|---|---|---|---|---|
| Duck | `data/duck` | Bird species: Indigo Bunting vs. Blue Grosbeak ("Bluebirds") | 108 | 39 | 4,212 | Welinder, Branson, Perona, Belongie. *The Multidimensional Wisdom of Crowds.* NeurIPS 2010 | CUBAM demo data, [welinder/cubam](https://github.com/welinder/cubam) `demo/bluebirds`; SQUARE lists the same data as "WB" | Tables II–IV, Figs. 4, 6 |
| RTE | `data/rte` | Textual entailment: does the text imply the hypothesis? | 800 | 164 | 8,000 | Snow, O'Connor, Jurafsky, Ng. *Cheap and Fast – But is it Good? Evaluating Non-Expert Annotations for Natural Language Tasks.* EMNLP 2008 | [zhangyuc/SpectralMethodsMeetEM](https://github.com/zhangyuc/SpectralMethodsMeetEM) (`rte_crowd.txt`, `rte_truth.txt`) | Tables II–IV, Figs. 4, 6 |
| SP | `data/sp` | Movie-review sentiment, positive or negative | 500 | 143 | 10,000 | Crowd labels: Venanzi et al., *Sentiment popularity – Amazon Mechanical Turk dataset*, University of Southampton, 2015 ([eprint 376544](https://eprints.soton.ac.uk/376544/)). Texts: Pang & Lee, ACL 2004 | `SP_amt.csv` from that eprint | Tables II–IV, Figs. 4, 6 |
| Product | `data/product` | Entity resolution: do two product records name the same product? (Abt-Buy) | 8,315 | 176 | 24,945 | Wang, Kraska, Franklin, Feng. *CrowdER: Crowdsourcing Entity Resolution.* PVLDB 5(11), 2012 | Tsinghua crowd-data collection ([dbgroup.cs.tsinghua.edu.cn/ligl/crowddata](https://dbgroup.cs.tsinghua.edu.cn/ligl/crowddata/)) of Zheng, Li, Li, Shan, Cheng. *Truth Inference in Crowdsourcing: Is the Problem Solved?* PVLDB 10(5), 2017 | Tables II–IV, Figs. 4–6 |
| Tweet | `data/tweet` | Tweet sentiment, positive or negative | 1,000 | 83 | 5,000 | Mozafari, Sarkar, Franklin, Jordan, Madden. *Scaling Up Crowd-Sourcing to Very Large Datasets: A Case for Active Learning.* PVLDB 8(2), 2014 (preprint arXiv:1209.3686) | [ipeirotis/Get-Another-Label](https://github.com/ipeirotis/Get-Another-Label) `data/BarzanMozafari`. It is SQUARE's "BM" (Sheshadri & Lease, HCOMP 2013) | Tables II–IV, Figs. 4, 6 |

## Multiple-choice datasets

| Name | Folder | Task | Options | Questions | Workers | Labels | Original paper | Our copy | Used in |
|---|---|---|---|---|---|---|---|---|---|
| Music | `data/music` | Genre of a 30 s music excerpt | 10 | 700 | 44 | 2,945 | Rodrigues, Pereira, Ribeiro. *Gaussian Process Classification and Active Learning with Multiple Annotators.* ICML 2014. Audio from GTZAN (Tzanetakis & Cook, 2002) | `MS.csv` | Tables II–IV, Fig. 4 |
| Face Sentiment | `data/face_sentiment` | Facial expression: neutral, happy, sad, angry | 4 | 584 | 27 | 5,242 | Mozafari et al., PVLDB 2014 (see Tweet). Released on Barzan Mozafari's dataset page (people.csail.mit.edu/barzan/datasets/crowdsourcing) | `answer.csv`, `truth.csv`, `workers.csv` | Tables II–IV, Fig. 4 |
| Weather Sentiment | `data/weather_sentiment` | Sentiment of a weather tweet (negative, neutral, positive, unrelated, can't tell) | 5 | 300 | 110 | 5,995 | Venanzi et al., *Weather Sentiment – Amazon Mechanical Turk dataset*, University of Southampton, 2015 ([eprint 376543](https://eprints.soton.ac.uk/376543/)). Re-collection on AMT of CrowdFlower's weather data from the 2013 Crowdsourcing at Scale challenge. Used in Venanzi, Guiver, Kohli, Jennings. *Time-Sensitive Bayesian Information Aggregation for Crowdsourcing Systems.* JAIR 56, 2016 (arXiv:1510.06335) | `answer.csv`, `truth.csv`, `workers.csv` | Tables II–IV, Fig. 4 |
| CIFAR-10H | `data/cifar10h` | Object class of a CIFAR-10 test image | 10 | 9,972 | 250 | 50,000 | Peterson, Battleday, Griffiths, Russakovsky. *Human Uncertainty Makes Classification More Robust.* ICCV 2019 | [jcpeterson/cifar-10h](https://github.com/jcpeterson/cifar-10h). **Subsample:** 250 of the 2,571 annotators, with all 200 votes each | Tables II–IV, Figs. 4, 5 |
| Chinese, English, IT, Medicine, Pokémon, Science | `data/chinese`, `data/english`, `data/it`, `data/medicine`, `data/pokemon`, `data/science` | Exam questions (heterogeneous: an option means something different on every question) | 4–6 | 20–36 each | 36–111 | 900–2,220 | Li, Baba, Kashima. *Hyper Questions: Unsupervised Targeting of a Few Experts in Crowdsourcing.* CIKM 2017 | dataset page of the Kashima lab ([ml.ist.i.kyoto-u.ac.jp/?p=1171](https://www.ml.ist.i.kyoto-u.ac.jp/?p=1171)) | Table V |
