# 멀티모달 비꼼(Sarcasm) 탐지를 위한 동적 분류기 선택

> PUCPR *Experiência Criativa: Projeto Transformador II* 팀 프로젝트 (Equipe 7)

## 30초 요약

- **질문**: 텍스트·문맥·음성·얼굴 사이의 감정 불일치(incongruência)가 "어떤 분류기를 믿을지" 고르는 기준(동적 선택, DS)으로 쓸 수 있는가?
- **결과**: 아니었다. 정적 분류기(F1-macro 80.1)와 동적 선택(최고 79.3), Soft-MoE(78.3) 사이에 통계적으로 유의한 차이가 없었다.
- **원인 분석**: 감정 추출기가 사람 주석과 거의 맞지 않았고(kappa ≤ 0.27), "모달리티가 모두 일치"하는 그룹의 81%는 사실 "넷 다 중립"이었다. 즉 신호 자체가 노이즈였다. 이를 추가 실험(ablation)으로 확인했다.

## 내 역할

이 프로젝트는 역할을 엄격히 나누기보다 팀원 모두가 조금씩 함께 진행했다. 그중 내가 맡은 부분은 다음과 같다.

- **선행 연구 조사 및 논문 II절(Trabalhos Relacionados) 수정**: 검토한 연구별로 데이터셋, 평가 지표, 결과를 정리
- **논문 초록(Resumo) 작성**
- **발표**: 문제 정의, 연구 동기, 연구 질문(비꼼이 왜 어려운가: 다중 모달리티, 비꼼 유형, 불일치 개념)
- 실험 파이프라인 전체(split → 표현 추출 → 풀 선택 → 동적 선택/Soft-MoE → 통계 검정)의 개념을 이해하고 설명할 수 있다.

## 배운 점

> (초안입니다. 본인 말로 고쳐 쓰세요)

- 가설이 맞지 않은 **부정적 결과**도 원인을 추적하면(추출기 노이즈, 풀 다양성 부족) 의미 있는 결론이 된다는 것
- split 간 분산(표준편차 5~7p.p.)이 방법 간 차이보다 커서, 평균 점수만이 아니라 통계 검정과 대조군(무작위 그룹)이 필요하다는 것
- 오라클(91.0)과 실제 선택기 사이의 간극처럼, "가능성"과 "실제 활용"은 다르다는 것

---

## 개요

텍스트, 문맥, 음성, 얼굴 사이의 감정 극성 불일치가 멀티모달 비꼼 탐지에서 동적 선택(DS)의 **명시적인 역량 기준**으로 작동하는지, 정적 분류기와 Soft-MoE 구조와 비교해 검증한다.

- **데이터셋**: MUStARD++, 1202개 발화(비꼼 601 / 비비꼼 601), 비디오·음성·자막·직전 대화 문맥 포함, 화자 27명
- **주요 결과**: 정적 분류기(SVM, 3개 모델 투표)의 평균 F1-macro가 80.1로 가장 높았다. 최고의 DS는 KNORA-U(변형에 따라 79.2~79.3), Soft-MoE는 78.3이었다. 방법 간 차이는 통계적으로 유의하지 않았고, 불일치 기반 라우팅도 결과를 유의하게 바꾸지 못했다. 오라클은 정확도 91.0으로 개선 여지는 보였지만 선택기가 이를 활용하지 못했다.

## 시스템 개요

```
                    MUStARD++ (1202 발화)
                             |
      화자 기준 10개 split: TRAIN ~70% | DSEL ~15% | TEST ~15%
                             |
          +------------------+-------------------+
          |                                      |
   표현 추출                               모달리티별 감정 가치(valence)
   (BART, wav2vec2, 얼굴)                          |
          |                                불일치 계산
   풀 선택 (TRAIN에서 CV)                          |
   후보 45개 -> 전문가 7개                 그룹 A/B (4개 모달리티 일치 여부)
          |                               및 충돌 그룹 (긍정 x 부정)
   고정된 풀 (TRAIN으로 학습)                      |
          |                                      |
          +-----------+--------------+-----------+
                      |              |
              동적 선택(DS)         Soft-MoE
          (DSEL을 질의 공간으로)   (DSEL로 학습한 MLP gate)
          OLA | KNORA-E | KNORA-U
          무라우팅 | A/B | 충돌 | 무작위 대조군
                      |              |
                      +------+-------+
                             |
          TEST에서 평가 (정적: SVM, LR, RF, 투표와 비교)
                             |
          10개 split 집계 + 통계 검정
```

| 데이터 구간 | 역할 |
|---|---|
| Train | 분류기를 고르고 학습한다. 이후 고정(freeze)한다. |
| DSEL | 동적 선택의 이웃 탐색 기반이며 MoE gate의 학습 데이터다. |
| Test | 최종 성능 측정에만 쓴다. 어떤 파라미터도 여기서 고르지 않는다. |

분할은 항상 **화자 단위**다. 한 등장인물의 모든 발화는 같은 구간에 들어간다.

## 1. Split

최종 실험은 10개 split(`data/splits/split_00` ~ `split_09`)을 사용하며, `src/data/create_splits_repetidos.py`가 생성한다. 자세한 내용은 `src/data/README.md`를 참고한다.

- seed를 0, 1, 2, … 순서로 돌려 **수락 기준을 통과한 처음 10개**를 사용한다. 기준: DSEL과 Test가 각각 120~240개 발화, 비꼼 비율 40~60%
- **기준이 필요한 이유**: MUStARD++는 화자가 27명뿐이고 편차가 크다(CHANDLER 한 명이 157개 발화, 76%가 비꼼). 통제하지 않으면 seed 0~9에서 DSEL이 49~365개, Test의 비꼼 비율이 27~60%로 들쭉날쭉했다.
- 수락된 seed: 8, 18, 30, 45, 46, 48, 70, 96, 100, 111 (총 112개 seed 시도)

| | Train | DSEL | Test |
|---|---|---|---|
| split당 발화 수 | 744~880 | 136~230 | 126~228 |
| split당 화자 수 | 18 | 4 | 5 |
| split당 그룹 A | 95~135 | 16~38 | 16~49 |

## 2. 표현(분류기 입력)

| 모달리티 | 표현 | 차원 |
|---|---|---|
| 텍스트(발화) | `facebook/bart-base`, 은닉 상태 평균 | 768 |
| 문맥(이전 발화) | `facebook/bart-base`, 은닉 상태 평균 | 768 |
| 음성 | `facebook/wav2vec2-base-960h`, 시간 평균 | 768 |
| 얼굴 | 7개 표정 확률의 평균·표준편차, 얼굴 수, 부재 지시자 | 16 |

합계 2320차원. 자세한 내용은 `src/features/README.md`.

## 3. 감정 가치와 불일치 그룹

모달리티마다 사전학습된 감정 분류기가 감정 분포를 내고, **가치(valence) = P(긍정) − P(부정)** (−1 ~ +1)로 계산한다. 가장 확률이 높은 감정이 극성을 정한다.

- 긍정: happy
- 부정: angry, disgust, fear, sad
- 중립: neutral, surprise, 또는 신호 없음(빈 입력, 얼굴 없음)

| 모달리티 | 감정 분류기 |
|---|---|
| 텍스트, 문맥 | `Tanneru/Emotion-Classification-DeBERTa-v3-Large` |
| 음성 | `iic/emotion2vec_plus_large` |
| 얼굴 | `mo-thecreator/vit-Facial-Expression-Recognition` (ViT), MTCNN으로 검출한 얼굴에 적용 |

- **그룹 A**: 4개 모달리티의 극성이 모두 같음(일치)
- **그룹 B**: 하나 이상이 다름(불일치)
- **충돌**: 적어도 한 쌍이 서로 반대 극성(긍정 × 부정). 중립은 불일치로 세지 않는다. 충돌 330개 / 비충돌 872개이며, A/B는 173 대 1029로 훨씬 불균형하다.

불일치는 분류기의 feature로 **들어가지 않는다**. 라우팅에 쓰이는 그룹만 정한다. (`src/incongruence/README.md`)

## 4. 전문가 7개 풀

split마다 Train만 써서 다시 만든다. (`src/pool_selection/README.md`)

1. 후보 45개: 모달리티 조합 15개 × 분류기 3종(SVM, 로지스틱 회귀, 랜덤 포레스트)
2. 화자 단위 층화 교차검증(5-fold) + 하이퍼파라미터 그리드 탐색, 기준은 F1-macro
3. 상위 15개에서 탐욕적 선택: `0.7 × 정규화 성능 + 0.3 × 이미 뽑힌 멤버와의 평균 불일치율`로 7개가 될 때까지
4. 선택된 7개를 Train 전체로 최종 학습 (`src/pool_training/README.md`)

70개 멤버(split 10개 × 7개)의 구성:

| 모달리티 | 멤버 비율 | 분류기 | 멤버 비율 |
|---|---|---|---|
| 문맥 | 98.6% | SVM | 52.9% |
| 음성 | 64.3% | 로지스틱 회귀 | 31.4% |
| 텍스트 | 61.4% | 랜덤 포레스트 | 15.7% |
| 얼굴 | 52.9% | | |

## 5. 동적 선택

각 Test 발화마다 DSEL에서 가장 비슷한 **k = 7**개 이웃을 찾고, 어떤 멤버가 그 이웃들을 맞혔는지 본다. 이웃 공간은 4개 모달리티를 이어 붙인 것으로, 각각 표준화(Train 기준)와 L2 정규화를 한다. (`src/selection/README.md`)

| 방법 | 결정 방식 |
|---|---|
| OLA | 이웃을 가장 많이 맞힌 멤버 1명 |
| KNORA-E | 이웃을 **모두** 맞힌 멤버만 투표 (없으면 이웃 수를 줄임) |
| KNORA-U | 모든 멤버가 투표하고, 가중치 = 맞힌 이웃 수 |

| 라우팅 | 이웃을 찾는 범위 | 무엇을 확인하나 |
|---|---|---|
| 무라우팅 | DSEL 전체 | 기준선 |
| A/B | 발화와 같은 그룹의 DSEL만 | 불일치의 효과 |
| 무작위 | A와 B와 같은 크기로 DSEL에서 무작위로 나눈 그룹(10회 추출, 평균) | 불일치 효과와 "이웃을 제한한 효과"를 분리 |
| 충돌 | 발화와 같은 충돌 그룹의 DSEL만 | 중립을 불일치로 세지 않는 불일치 |
| 충돌 무작위 | 충돌 그룹과 같은 크기의 무작위 그룹 | 충돌 라우팅의 대조군 |

## 6. Soft-MoE

같은 7개 멤버의 확률을 gate가 주는 가중치로 합친다. (`src/moe/README.md`)

- Gate: 4개 모달리티 입력(2320차원) → 32 뉴런 → ReLU → dropout 0.2 → 7개 멤버에 대한 softmax (약 7.45만 파라미터)
- DSEL에서 이진 교차 엔트로피, Adam(lr 0.001, weight decay 0.0001), 배치 32, 최대 200 epoch, patience 20으로 학습
- gate는 불일치 정보를 받지 않는다.

## 7. 정적 분류기

Train에서 한 번 학습해 모든 발화에 동일하게 적용한다. 4개 모달리티를 모두 쓰는 SVM, 로지스틱 회귀, 랜덤 포레스트(하이퍼파라미터는 풀의 교차검증 결과)와 3개의 투표. (`src/static/README.md`)

평가: Test의 F1-macro(주지표), 정확도, 정밀도, 재현율. Friedman + Nemenyi, 대응 Wilcoxon + Holm(α = 0.05), 난수 seed 42.

---

## 결과 (10개 split, Test)

평균 ± 표준편차, 10개 split 기준.

| 방법 | F1-macro | 최악–최고 split | 정확도 | 평균 순위 |
|---|---|---|---|---|
| 정적 3개 투표 | 80.1 ± 5.6 | 69.3–85.4 | 80.4 | 7.20 |
| 정적 SVM | 80.1 ± 5.8 | 67.8–85.4 | 80.3 | 8.45 |
| KNORA-U · 충돌 | 79.3 ± 6.0 | 66.8–86.0 | 79.6 | 7.50 |
| KNORA-U · 무라우팅 | 79.2 ± 6.0 | 66.8–86.0 | 79.5 | 7.60 |
| KNORA-U · A/B | 79.2 ± 6.0 | 66.8–86.0 | 79.5 | 8.80 |
| KNORA-U · 무작위 | 79.2 ± 6.0 | 66.8–86.0 | 79.5 | 7.75 |
| KNORA-U · 충돌 무작위 | 79.2 ± 5.9 | 66.8–86.0 | 79.5 | 8.05 |
| KNORA-E · A/B | 78.7 ± 6.1 | 65.8–86.0 | 78.9 | 10.70 |
| KNORA-E · 충돌 | 78.5 ± 6.0 | 66.3–85.4 | 78.7 | 11.55 |
| KNORA-E · 충돌 무작위 | 78.5 ± 6.1 | 65.8–85.9 | 78.8 | 11.60 |
| Soft-MoE | 78.3 ± 5.3 | 67.8–86.6 | 78.6 | 9.70 |
| KNORA-E · 무작위 | 78.3 ± 6.4 | 65.4–86.8 | 78.6 | 10.90 |
| OLA · 무라우팅 | 78.2 ± 6.9 | 63.7–85.4 | 78.4 | 11.85 |
| OLA · A/B | 78.2 ± 6.8 | 64.3–84.6 | 78.4 | 11.45 |
| OLA · 무작위 | 78.2 ± 6.6 | 64.1–84.9 | 78.4 | 12.50 |
| OLA · 충돌 무작위 | 78.2 ± 6.6 | 64.2–84.9 | 78.4 | 13.00 |
| KNORA-E · 무라우팅 | 78.2 ± 6.7 | 64.8–87.2 | 78.5 | 11.00 |
| OLA · 충돌 | 78.1 ± 6.6 | 63.7–85.3 | 78.3 | 13.35 |
| 정적 RF | 77.7 ± 6.5 | 65.0–84.9 | 78.1 | 14.05 |
| 정적 LR | 77.4 ± 5.0 | 66.8–83.8 | 77.7 | 13.00 |

참고 기준(통계 비교 대상 아님):

| 기준 | F1-macro | 최악–최고 split | 정확도 |
|---|---|---|---|
| 풀 투표 | 79.2 ± 5.9 | 66.8–86.0 | 79.5 |
| 최고 멤버 | 78.6 ± 6.8 | 63.7–85.4 | 78.8 |
| 최악 멤버 | 75.8 ± 6.3 | 65.0–84.1 | 76.1 |
| 오라클(멤버 중 하나라도 맞힘) | — | — | 91.0 |

**핵심 해석**

- 정적 분류기(SVM, SVM·LR·RF 다수결)의 F1-macro가 평균 80.1로 가장 높았다.
- 최고의 DS인 KNORA-U는 모든 변형에서 79.2~79.3(무라우팅 포함)으로, Soft-MoE(78.3)보다 약 0.9p.p. 높지만 유의하지 않았다(p = 0.492, Holm = 1.0).
- 20개 방법에 대한 Friedman 검정: χ² = 26.61, p = 0.114. Nemenyi 임계 거리(9.38)를 넘는 쌍은 없었다.
- 오라클은 정확도 91.0(더 다양한 풀에서는 93.2)으로 개선 여지를 보여주지만, 현재 선택기는 이를 활용하지 못한다.
- **무작위 대조군**(같은 크기의 무작위 그룹)이 실제 라우팅과 같은 값을 냈다. Wilcoxon 12개 검정 모두 Holm 보정 p = 1.0이므로, 불일치는 "이웃 범위를 제한"한 것 외의 역량 정보를 주지 못했다.
- split 간 변동(표준편차 5~7p.p.)이 방법 간 차이보다 크다.

### 불일치 라우팅의 효과

| 방법 | 비교 | Δ F1 (pp) | 승 / 무 / 패 | p | p (Holm) |
|---|---|---|---|---|---|
| OLA | A/B × 무라우팅 | 0.0 | 6 / 1 / 3 | 0.820 | 1.0 |
| OLA | A/B × 무작위 | 0.0 | 8 / 0 / 2 | 0.432 | 1.0 |
| KNORA-E | A/B × 무라우팅 | +0.5 | 7 / 0 / 3 | 0.275 | 1.0 |
| KNORA-E | A/B × 무작위 | +0.4 | 7 / 0 / 3 | 0.375 | 1.0 |
| KNORA-U | A/B × 무라우팅 | 0.0 | 1 / 7 / 2 | 1.000 | 1.0 |
| KNORA-U | A/B × 무작위 | 0.0 | 1 / 4 / 5 | 0.438 | 1.0 |
| OLA | 충돌 × 무라우팅 | −0.1 | 4 / 1 / 5 | 0.734 | 1.0 |
| OLA | 충돌 × 충돌 무작위 | −0.1 | 5 / 0 / 5 | 0.695 | 1.0 |
| KNORA-E | 충돌 × 무라우팅 | +0.3 | 5 / 1 / 4 | 0.652 | 1.0 |
| KNORA-E | 충돌 × 충돌 무작위 | 0.0 | 5 / 0 / 5 | 0.846 | 1.0 |
| KNORA-U | 충돌 × 무라우팅 | 0.0 | 2 / 6 / 2 | 0.875 | 1.0 |
| KNORA-U | 충돌 × 충돌 무작위 | 0.0 | 4 / 3 / 3 | 0.812 | 1.0 |

그룹별 F1-macro (탐색적 분석. 그룹 A는 split당 약 27개 발화뿐):

| 방법 | 그룹 A: 무 / A/B / 무작위 | 그룹 B: 무 / A/B / 무작위 |
|---|---|---|
| OLA | 77.7 / 80.8 / 78.5 | 78.2 / 77.7 / 78.0 |
| KNORA-E | 79.0 / 80.9 / 79.1 | 78.1 / 78.3 / 78.1 |
| KNORA-U | 81.1 / 81.2 / 80.9 | 78.8 / 78.8 / 78.9 |

그룹 A에서는 A/B 라우팅이 OLA에서 2~3점, KNORA-E에서 약 2점 높은 경향이 있다. 하지만 표준편차가 9~11점이고 이 차이는 검정하지 않았다.

## 왜 라우팅이 도움이 되지 않았나

**불일치 신호가 노이즈였다.** 모달리티별 극성 추정이 MUStARD++의 명시적 감정 주석과 거의 맞지 않았다(kappa 최대 0.27, 텍스트). 추출기는 사람이 감정을 본 발화의 약 절반을 중립으로 분류했다.

| 모달리티 | 일치율 (%) | Kappa | 중립 (%)* |
|---|---|---|---|
| 텍스트 | 55.7 | 0.27 | 57.6 |
| 문맥 | 40.9 | 0.06 | 52.8 |
| 음성 | 51.8 | 0.24 | 42.8 |
| 얼굴 | 41.8 | 0.10 | 46.2 |

\* 주석상 감정이 있는데 추출기가 중립으로 낸 비율

그룹 A 173개 중 141개(81%)는 4개 모달리티가 같은 감정을 보여서가 아니라 **모두 중립으로 분류돼서** 그 그룹에 들어갔다. 사실상 A/B는 "일치 / 불일치"가 아니라 "감정이 검출되지 않은 발화 / 나머지"를 나눈 셈이다. 극성 임계값 τ 조정, 화자 얼굴만 다시 추출하는 방법 등을 시도했지만 Train 밖에서 일관되게 좋아지지 않았다.

**풀의 다양성이 낮았다.** 멤버 간 kappa가 split당 0.67~0.83이고, 멤버의 98.6%가 문맥을 쓴다. 다양성 가중치를 낮춰(α = 0.2, 0) 오라클을 91.0에서 최대 93.2까지 올렸지만, KNORA-U는 최대 0.4점만 변했고 표준 설정과 유의한 차이가 없었다(Wilcoxon + Holm, 보정 p = 1.0). 오라클이 새로 맞힌 사례는 지역 역량 추정이 좀처럼 고르지 않는 분류기에서 나왔다.

## 민감도 분석

- **k**: 3~15에서 방법·라우팅별 평균 F1-macro 변화가 최대 0.7점 (예: KNORA-U 무라우팅 79.0~79.3)
- **풀의 성능 가중치**: 0.0~1.0에서 DSEL의 풀 투표 F1-macro는 78.2~78.6, 멤버 간 불일치율은 17.6%에서 12.6%로 감소. 11개 가중치가 split당 2~6개의 서로 다른 풀을 만든다.

## 오류 분석

| 방법 | 정답 | 선택기 오류 | 풀 오류 |
|---|---|---|---|
| 정적 3개 투표 | 79.9 | 10.9 | 9.2 |
| 정적 SVM | 79.8 | 11.0 | 9.2 |
| KNORA-U 무라우팅 | 79.1 | 11.5 | 9.5 |
| KNORA-E 라우팅 | 78.6 | 12.0 | 9.5 |
| Soft-MoE | 78.3 | 12.3 | 9.5 |
| OLA 무라우팅 | 78.0 | 12.5 | 9.5 |

10개 split의 Test 발화 1788개 대비 %. 정적 분류기의 "풀 오류"는 풀의 어떤 멤버도 맞히지 못한 발화를 뜻한다.

- 오류는 **비꼼이 아닌 발화**에 몰려 있다. 풀 오류가 비꼼 아닌 발화에서 15.6%, 비꼼 발화에서 2.9%. 풀은 비꼼으로 예측하는 경향이 있다(재현율 83~88%, 정밀도 73~77%).
- 풀 다양성이 낮다: 멤버 쌍 평균 kappa 0.67~0.83, 불일치율 8.7~16.0%
- 선택기에 남은 여지: 약 12%의 발화는 어떤 멤버가 맞히는데 선택기가 틀린 쪽을 고른다.

<details>
<summary><b>추가 실험(Ablation)</b></summary>

첫 10개 split 실험 이후, 라우팅이 왜 도움이 되지 않았는지 이해하려고 수행했다. 주 설정(표준 풀, 원래 그룹)은 바뀌지 않고, 실험마다 한 요소만 바꾼다.

### 감정 추출기 진단
`src/analysis/diagnostico_extratores.py`가 각 모달리티의 극성을 MUStARD++의 명시적 감정(`Explicit_Emotion`)과 가치(`Valence`) 주석과 비교한다.

| 모달리티 | 극성 일치율 | Kappa | 주석에 감정이 있을 때 중립 | 주석 가치와의 Spearman |
|---|---|---|---|---|
| 텍스트 | 55.7% | 0.27 | 57.6% | 0.12 |
| 문맥 | 40.9% | 0.06 | 52.8% | 0.05 |
| 음성 | 51.8% | 0.24 | 42.8% | 0.10 |
| 얼굴 | 41.8% | 0.10 | 46.2% | 0.02 |

- 추출기는 주석자가 감정을 표시한 발화의 절반에서 "중립"을 낸다.
- 그룹 A는 81%(173개 중 141개)가 "전부 중립"인데, 주석자는 그룹 A 발화의 42.8%에서 감정을 본다.
- 문맥은 주석 대상 발화와 다른 내용을 담고 있어 일치율이 낮은 것이 당연하다.

### 추출기 보정(극성 보정)
4개 모달리티에 같은 규칙: V = P(happy) − P(부정), V > τ면 긍정, V < −τ면 부정, 그 사이는 중립. split마다 `src/incongruence/calibrar_polaridade.py`가 **Train만으로** 모달리티별 추출기와 τ를 정한다(`Explicit_Emotion`과 kappa 기준). DSEL과 Test는 확인용이다.

- 텍스트·문맥 후보: 기존 DeBERTa, `j-hartmann/emotion-english-distilroberta-base`(MELD 포함 데이터로 학습), 문맥은 직전 발화만 쓰는 변형도 포함
- 음성(emotion2vec+)은 추출기 유지, τ만 조정
- 얼굴은 **말하는 인물만** 다시 추출: YuNet으로 얼굴을 검출·추적(초당 3프레임, 장면 전환은 넘지 않음), SFace로 얼굴 정체성을 구하고, 인물별 평균 얼굴(프로토타입)을 반복 보정해 화자의 트랙을 고른다. 인물과 닮은 얼굴이 없으면 화면 밖 화자로 보고 중립 처리. 감정은 `trpakov/vit-face-expression`으로 추정. 처음 40개 발화를 눈으로 확인했을 때 정체성 기반 선택은 모두 올바른 인물이었고, 가장 큰 얼굴을 고르는 방식은 약 60%만 맞았다.
- 출력: `data/processed/incongruence_calibrada/<split>.csv`. `--incongruencia calibrada`로 라우팅에 사용(변형 `inc_calibrada`, 풀은 동일)

### 풀 변형

| 변형 | 바뀌는 것 | 폴더 |
|---|---|---|
| 표준 | 다양성 0.3, 문맥 제한 없음 | (하위 폴더 없음) |
| `--diversity 0.8` | 다양성 가중치 0.8 | `div_0.8` |
| `--diversity 1.0` | 첫 멤버 이후 다양성만 | `div_1.0` |
| `--max-contexto 4` | 문맥 사용 멤버 최대 4개 | `div_0.3_ctx_max4` |

각 split의 교차검증을 재사용(`reselect_pool.py`)하고 7개 멤버의 선택과 학습만 다시 한다. 선택 기준은 DSEL의 풀 투표 F1-macro이며 Test는 보고용이다. `src/compare_variants.py`가 표준 설정과 Wilcoxon + Holm으로 비교한다.

### Ablation 결과 (10개 split)

**추출기**: Train 밖에서는 어떤 보정도 주석과의 일치를 일관되게 높이지 못했다. 보정은 모든 split에서 텍스트에 DeBERTa를 골랐고 j-hartmann은 이기지 못했다. 보정된 텍스트는 DSEL에서 올랐지만(kappa 0.263 → 0.294) Test에서는 오르지 않았다(0.292 → 0.286). 문맥·음성·얼굴은 둘 다에서 떨어졌다. 화자 얼굴만 쓰는 방식(argmax, 전체 발화)은 kappa 0.09로 기존 얼굴(0.10)과 비슷했고, 보정하면 DSEL(0.109 → 0.093)과 Test(0.085 → 0.068)에서 오히려 떨어졌다. kappa 최대치는 여전히 텍스트의 약 0.29다.

**라우팅**: 어떤 변형에서도 12개 검정 중 유의한 것이 없었다(Holm p = 1.0).

| 변형 | DSEL의 투표 F1 | Test 오라클 | KNORA-U 무라우팅 | Soft-MoE |
|---|---|---|---|---|
| 표준(다양성 0.3) | 78.3 | 91.0 | 79.2 | 78.3 |
| 다양성 0.8 | 78.5 | 91.6 | 79.3 | 77.5 |
| 다양성 1.0 | 78.6 | 93.2 | 79.6 | 76.8 |
| 문맥 멤버 최대 4개 | 77.4 | 93.1 | 79.2 | 77.4 |
| 보정된 불일치(같은 풀) | 78.3 | 91.0 | 79.2 | 77.9 |

- 표준 설정과 다른 변형은 없었다(Wilcoxon + Holm, 보정 p = 1.0).
- 보정된 그룹(화자 얼굴 포함)에서도 라우팅은 달라지지 않았다. 유의한 검정 없음, 차이는 −0.3 ~ +0.6점.
- 다양성을 높이면 오라클은 오르지만 동적 선택은 이를 활용하지 못했다. 문맥 없는 멤버가 더 약하기 때문이다.
- **결정**: 표준 풀을 주 설정으로 유지한다(결과를 보기 전에 고정). 변형은 ablation으로 둔다. 다양성 1.0의 DSEL 이점(0.3점)은 노이즈 범위다.
- Soft-MoE는 같은 풀에서도 실행마다 0.3~0.4점 변한다(gate 학습이 결정적이지 않음).

</details>

<details>
<summary><b>계산 비용</b></summary>

| 단계 (split당) | 시간 | CPU | 최대 메모리 |
|---|---|---|---|
| 풀 선택 (Train CV) | 1469 s (약 24.5분) | 21027 s | 3544 MB |
| 고정 풀 학습 | 7.7 s | 14.7 s | 195 MB |
| 동적 선택 (무·A/B·충돌 + 무작위 20회, 3개 방법) | 106.3 s | 161.3 s | 306 MB |
| Soft-MoE (gate 학습 + 테스트) | 8.4 s | 8.8 s | 1239 MB |
| 정적 (풀 CV 재사용) | 4.4 s | 7.3 s | 199 MB |

| 접근 | 하이퍼파라미터 탐색의 학습 횟수 | 최종 학습 | 추가 학습 파라미터 |
|---|---|---|---|
| 정적 | 378 | 3 | 0 |
| 풀 + 동적 선택 | 5670 | 7 | 0 |
| 풀 + Soft-MoE | 5670 | 7 | 74503 |

동적 선택의 결정은 발화당 약 0.05 ms다. Soft-MoE는 학습 가능한 파라미터 74503개를 더한다.

</details>

## 한계와 향후 과제

- **화자가 적다**: MUStARD++는 27명뿐이고 편차가 크다. 수락 기준을 써도 방법보다 split의 영향이 크다.
- **통계적 검정력**: split이 10개라서 1~2점 차이를 검출하기 어렵다. "유의하지 않다"가 "방법이 동등하다"는 뜻은 아니다.
- **그룹 A가 작다**: split당 Test 16~49개 발화여서 그룹별 결과는 기술적(descriptive) 수준이다.
- **문맥에 치우친 풀**: 멤버의 98.6%가 문맥을 쓰므로 동적 선택이 활용할 상보성이 제한된다.
- **불일치 신호의 노이즈**: 감정 추출기와 사람 주석의 일치가 낮고(kappa 최대 약 0.3), 어떤 보정도 Train 밖에서 개선하지 못했다.
- **Soft-MoE의 비결정성**: 같은 풀에서 실행마다 0.3~0.4점 변한다.
- **향후 과제**: 선택기 개선, 감정 추출을 대체할 방법 탐색, 불일치를 MoE gate의 입력으로 사용하는 방안

<details>
<summary><b>저장소 구조</b></summary>

| 경로 | 기능 |
|---|---|
| `src/data/` | MUStARD++ 준비, 10개 split 생성, 음성 추출, 시각 전처리(프레임 추출, MTCNN 얼굴 검출, ViT 표정 인식) |
| `src/features/embeddings/` | 분류기 표현(BART, wav2vec2, 얼굴) |
| `src/features/valencia/` | 모달리티별 감정·가치, 텍스트·문맥 대체 추출기(`extratores_alternativos.py`), 화자 얼굴 재추출(`extract_face_tracks.py`, `extract_face_emotions.py`) |
| `src/incongruence/` | 원래 불일치 그룹(`build_incongruence.py`)과 보정 그룹(`calibrar_polaridade.py`) |
| `src/pool_selection/` | 후보 45개의 CV, 멤버 7개 선택(`build_pool.py`), 변형(`reselect_pool.py`), 다양성 민감도(`compare_diversity.py`). `config.py`가 split·변형별 경로를 정의 |
| `src/pool_training/` | 고정 풀의 학습과 불러오기 |
| `src/selection/` | 모든 라우팅의 동적 선택(`ds_routing.py`) |
| `src/moe/` | Soft-MoE |
| `src/static/` | 멀티모달 정적 분류기 |
| `src/analysis/` | 추출기와 주석 비교 진단 |
| `src/run_experiment.py` | 한 split(`--split 00`) 또는 전체(`--split all`) 실험 실행 |
| `src/aggregate_splits.py` | 한 설정의 10개 split 집계 |
| `src/compare_variants.py` | ablation과 표준 설정 비교 |
| `src/statistical_comparison.py` | McNemar + Holm, split별 bootstrap(보조) |

`src/` 하위 폴더 중 스크립트가 둘 이상인 곳에는 각자의 README가 있다.

**결과 위치**

| 경로 | 내용 |
|---|---|
| `data/splits/split_XX/` | split별 Train, DSEL, Test. 요약은 `splits_resumo.csv` |
| `data/results/pool/split_XX/` | 후보 CV, 풀 정의, 고정 풀, 다양성 민감도 |
| `data/processed/selection/split_XX/` | 동적 선택. k 민감도는 `k_<K>/` |
| `data/processed/moe/`, `static/`, `eval/` | Soft-MoE, 정적, split의 요약과 비용 |
| `data/processed/final/` | 표준 설정의 집계 결과, ablation별 하위 폴더와 `comparacao_variantes.csv` |
| `data/processed/diagnostico/`, `extratores/`, `incongruence_calibrada/` | 추출기 진단과 보정 |
| `data/processed/statistical_comparison/split_XX/` | McNemar + Holm, bootstrap(보조) |

ablation은 같은 폴더에 하위 폴더(`div_0.8`, `div_1.0`, `div_0.3_ctx_max4`, `inc_calibrada`)를 더 두고 저장한다.

</details>

<details>
<summary><b>실행 방법</b></summary>

사전 준비: Python 3.10+, FFmpeg. `pip install -r requirements.txt`로 설치하고 저장소 루트에서 실행한다. MUStARD++ 비디오는 저장소에 없으므로 원본 데이터셋을 `data/raw/`에 내려받는다.

**1. 데이터 준비 (한 번)**
```bash
python src/data/prepare_mustard.py
python src/data/create_splits_repetidos.py

# 음성
python src/data/extract_audio.py

# 시각 처리
python src/data/extract_frames.py
python src/data/crop_faces_mtcnn.py
python src/data/visual_emotions.py

# 모달리티별 감정·가치, 불일치 그룹
python src/features/valencia/text_valence.py
python src/features/valencia/context_valence.py
python src/features/valencia/audio_valence.py        # 재개 가능: 다시 계산하려면 audio_valence.csv 삭제
python src/features/valencia/visual_valence.py
python src/incongruence/build_incongruence.py

# 분류기 표현
python src/features/embeddings/build_context_text.py
python src/features/embeddings/extract_text_features.py
python src/features/embeddings/extract_context_features.py
python src/features/embeddings/extract_audio_features.py
python src/features/embeddings/build_visual_features.py
```

**2. 주 실험**
```bash
python -m src.run_experiment --split all --include-k-sweep --include-diversity
python src/aggregate_splits.py
```
풀 선택이 가장 오래 걸린다(사용한 기기에서 split당 약 25분). 실행은 재개 가능하며 이미 학습된 풀은 재사용한다. `--only ds moe static`은 선택한 계열만, `--sem-estatistica`는 split별 McNemar/bootstrap(split당 약 5분)을 건너뛴다.

**3. 추가 실험**
```bash
# 풀 변형 (각 split의 CV 재사용)
python -m src.run_experiment --split all --only ds moe --diversity 0.8 --sem-estatistica
python -m src.run_experiment --split all --only ds moe --diversity 1.0 --sem-estatistica
python -m src.run_experiment --split all --only ds moe --max-contexto 4 --sem-estatistica

# 보정된 추출기와 그룹
python src/analysis/diagnostico_extratores.py
python src/features/valencia/extratores_alternativos.py
python src/features/valencia/extract_face_tracks.py      # 약 30분, 재개 가능
python src/features/valencia/extract_face_emotions.py
python src/incongruence/calibrar_polaridade.py
python -m src.run_experiment --split all --only ds moe --incongruencia calibrada --include-k-sweep --sem-estatistica

# 집계와 비교
python src/aggregate_splits.py div_0.8
python src/aggregate_splits.py div_1.0
python src/aggregate_splits.py div_0.3_ctx_max4
python src/aggregate_splits.py inc_calibrada
python src/compare_variants.py
```

</details>
