# SMALify 最適化の再現ガイド

このドキュメントは、SMALify レポジトリの **最適化（2D 画像/動画フィッティング）**と **3D フィッティング（fitter_3d）** を、あなた自身のレポジトリで再現するための実務的な手順をまとめたものです。実装の根拠は SMALify 本体のコードに準拠しています。

---

## 1. 再現の前提条件

### 1.1 必須データ/モデル

以下のモデルファイルやデータセットが必要です（SMALify の `config.py` で参照されるパスに配置）。

- **SMAL モデル**（SMALST の pkl 一式）
  - `data/SMALST/smpl_models/my_smpl_00781_4_all.pkl`
  - `data/SMALST/smpl_models/my_smpl_data_00781_4_all.pkl`
  - `data/SMALST/smpl_models/symIdx.pkl`
- **Pose prior**
  - `data/priors/walking_toy_symmetric_pose_prior_with_cov_35parts.pkl`
- **Unity shape prior**（犬用形状 prior）
  - `data/priors/unity_betas.npz`

参照先は `config.py` の SMAL セクションで定義されています。パス名はこの構成に合わせると再現が簡単です。

---

## 2. 2D 画像/動画フィッティング再現（smal_fitter）

### 2.1 手順の全体像

1. **入力データを用意**（BADJA または StanfordExtra）
2. `config.py` を調整
3. `smal_fitter/optimize_to_joints.py` を実行
4. 出力の `.pkl`, `.ply`, `.png` を確認

SMALify 本体では、`optimize_to_joints.py` 内で **multi-stage の最適化**が行われます。各ステージは `config.OPT_WEIGHTS` の列に対応し、損失重みと学習率、反復数を切り替えます。

---

### 2.2 `config.py` の必須設定

以下は最小限調整すべきパラメータです。

- **データパス**
  - `BADJA_PATH`, `STANFORD_EXTRA_PATH`
- **最適化対象**
  - `SEQUENCE_OR_IMAGE_NAME`（例: `badja:rs_dog`）
  - `IMAGE_RANGE`（動画時のみ）
  - `WINDOW_SIZE`
- **SMAL パス**
  - `SMAL_FILE`, `SMAL_DATA_FILE`, `SMAL_SYM_FILE`
- **最適化パラメータ**
  - `OPT_WEIGHTS`（損失重み・反復数・学習率）

`OPT_WEIGHTS` は以下の構造になっています：

```
OPT_WEIGHTS = [
    [w_joint_stage1, w_joint_stage2, ...],
    [w_sil_stage1,   w_sil_stage2,   ...],
    [w_betas_stage1, w_betas_stage2, ...],
    [w_pose_stage1,  w_pose_stage2,  ...],
    [w_limit_stage1, w_limit_stage2, ...],
    [w_splay_stage1, w_splay_stage2, ...],
    [w_temp_stage1,  w_temp_stage2,  ...],
    [n_iter_stage1,  n_iter_stage2,  ...],
    [lr_stage1,      lr_stage2,      ...],
]
```

これにより、最適化は「大まかな位置合わせ → 姿勢 → 形状 → シルエット」へと段階的に進みます。

---

### 2.3 実行コマンド

```
python smal_fitter/optimize_to_joints.py
```

実行結果は `checkpoints/<timestamp>/...` に保存されます。

- `.png` : 可視化
- `.ply` : メッシュ
- `.pkl` : パラメータ

---

## 3. 最適化ロジックの再現ポイント

### 3.1 最適化変数

`SMALFitter` では以下を最適化します：

- `global_rotation`
- `joint_rotations`
- `betas`
- `log_beta_scales`（Unity prior 時のみ）
- `trans`

`optimize_to_joints.py` ではステージ 0 で **`joint_rotations` と `betas` を固定**し、最初はトルソーの位置合わせを行います。

---

### 3.2 損失構成

`SMALFitter.forward()` 内で以下が加算されます：

1. **2D キーポイント損失**（MSE）
2. **シルエット損失**（L1）
3. **形状 prior**（ガウス分布正則化）
4. **姿勢 prior**（歩行 prior）
5. **Splay 正則化**
6. **Temporal 損失**（動画のみ）

これらの重みは `OPT_WEIGHTS` により各ステージで変化します。

---

## 4. 3D フィッティング再現（fitter_3d）

### 4.1 目的

SMAL モデルを **3D メッシュ群にフィット**させ、新しい形状空間を学習する用途です。

---

### 4.2 実行方法

```
python fitter_3d/optimise.py --mesh_dir <obj_dir> --scheme default --lr 1e-3 --nits 100
```

- `scheme` には `init / default / shape / pose / deform` を指定可能。
- 詳細は `fitter_3d/README.md` のスキーム説明を参照。

---

### 4.3 損失構成

`fitter_3d/trainer.py` では **Pytorch3D のメッシュ損失**を利用します：

- Chamfer distance
- Edge length
- Normal consistency
- Laplacian smoothing

---

## 5. 追加の再現上の注意点

- **Unity shape prior** は犬の `shape_family == 1` のみで使用されます（`FORCE_SMAL_PRIOR` で切替）。
- **Limb scaling** は Unity prior 時のみ推奨設定です。
- GPU が無い場合は CPU でも動作しますが、実行時間は大幅に増大します。

---

## 6. チェックリスト

- [ ] SMALST モデルと priors が `data/` 配下に揃っている
- [ ] `config.py` のパスが自分の環境に合っている
- [ ] `OPT_WEIGHTS` が想定通り（ステージ数・重み）
- [ ] `optimize_to_joints.py` が実行できる
- [ ] 出力が `checkpoints/` に保存されている

---

## 7. 参考リンク

- SMALify README: `README.md`
- 3D fitter README: `fitter_3d/README.md`
- 最適化コード: `smal_fitter/optimize_to_joints.py`
- 損失定義: `smal_fitter/smal_fitter.py`
- SMAL モデル実装: `smal_model/smal_torch.py`

