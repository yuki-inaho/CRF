# LLMオンボーディングサマリー

> この文書は、新任LLMエージェントが本リポジトリで安全に作業を始めるための要約です。公開管理されるため、ローカル絶対パス・個人情報・認証情報・外部データセット名は記載しません。

## 1. プロジェクト概要と目的

- **プロジェクト名称・領域:** CRF。画像セグメンテーションのためのDense Conditional Random Field推論ライブラリ。
- **最終成果物:** `densecrf` Pythonパッケージ。NumPy形式のunary potentialとRGB画像を入力に、確率マップとMAPラベルを返すCPU/GPU推論APIを提供する。
- **ビジネス背景・価値:** 画像のエッジを考慮してカテゴリラベルを平滑化・精製する再利用可能な推論部品を提供する。
- **現時点の進捗サマリ:** CPU/GPUのpybind11バインディングと`pixi`によるビルド環境がある。3クラス（M=3）のCPU/GPUバインディング対応は実装・回帰テスト済み。作業ツリーには別途未commitのリファクタリングがあり、これを既存変更と混在させないこと。

## 2. クリティカルな要求・制約

> 「壊してはいけない」品質・仕様ラインを箇条書きで列挙します。

- 公開APIは`densecrf.inference(unary, image, ...)`と`densecrf.DenseCRF`。`unary`は`(M, H, W)`、RGB画像は`(H, W, 3)`で、返値は確率マップと`(H, W)`のラベルマップである。
- GPU拡張は`setup.py`で`sm_61`向けにビルドされる。GPU非対応または対応外のラベル数では、意図しないGPU実行をさせない。
- バインディング済みラベル数は、CPUが`2, 3, 5, 10, 21, 40, 80, 256`、GPUが`2, 3, 5, 10, 21, 40`。GPUの大きなMはshared memory制約を確認してから追加する。
- CPU/GPU双方を変更した場合は、shape・確率和・ラベル値域・CPU/GPU一致をテストする。生成された`.so`、`build/`、example出力はcommitしない。
- `README.md`は元プロジェクトの説明を含み、現行のpybind11/pixiワークフローと異なる箇所がある。変更判断ではREADMEだけでなく、`pixi.toml`、`setup.py`、現行ソースを正とする。

## 3. 参照すべき合意済み資料

> 新任エージェントが必ず確認すべき一次資料の一覧です。パスと役割を記載します。

| 種別 | ファイル/リンク | 概要・用途 |
|------|------------------|------------|
| プロジェクト概要 | `README.md` | 元プロジェクトの背景・引用情報。現行実装との差異に注意。 |
| ビルド・依存定義 | `pixi.toml` | 環境、build/test/example/lint等のタスク、Python依存。 |
| ビルド実装 | `setup.py` | CPU pybind11拡張とCUDA拡張、`sm_61`指定。 |
| API仕様 | `src/densecrf/__init__.py` | Python API、入力整形、CPU/GPUバックエンド選択。 |
| CPUバインディング | `src/densecrf/src/densecrf_cpu_binding.cpp` | テンプレート化されたCPU推論とMごとの分岐。 |
| GPUバインディング | `src/densecrf/src/densecrf_gpu_binding.cu` | CUDA推論とGPU対応Mの分岐。 |
| ヘッダ実装 | `src/densecrf/include/` | DenseCRFおよびpermutohedral latticeの実装。 |
| テスト資産 | `tests/test_densecrf.py`、`tests/test_three_label_backend.py` | API・推論・CPU/GPU・M=3の回帰テスト。 |
| 実行例 | `examples/example_densecrf.py`、`examples/` | 同梱PPM画像を使う推論例。 |
| 要求定義書 / WBS | 未確認 | リポジトリ外の資料を参照する場合も、公開文書へローカル情報を転記しない。 |
| 既知課題リスト | 未確認 | issueまたは作業管理の正本を確認する。 |

## 4. タスク境界（任せること / 任せないこと）

### 任せるタスク

- Pythonラッパー、CPU/GPUバインディング、テスト、exampleの限定的な修正と回帰検証。
- 対応ラベル数の追加。ただしCPU/GPUの対応表、GPU資源制約、回帰テストを同時に更新する。
- build手順・公開API・テスト手順に変化がある場合の、この文書を含む公開ドキュメント更新。

### 任せないタスク

- `src/densecrf/include/`配下の外部由来header実装を、影響分析なしに編集すること。
- ローカルの画像、データセット、成果物、個人情報を公開管理ファイルへ書くこと。
- 他者の未commit変更のformat、stage、commit、削除、または`git add -A`。
- GPU実行可能性を検証しないままCUDAアーキテクチャ設定・対応M・メモリ前提を変更すること。

## 5. インタラクション方針

- **回答スタイル:** 日本語で、結論・根拠・次の安全な操作の順に簡潔に示す。
- **回答手順:** 作業前に`git status`と対象ファイルを確認し、変更後は対象のbuild/test/diffを実行して結果を分けて報告する。
- **禁止事項・注意:** 未検証の成功を断定しない。要求外の可視化、データ処理、長時間バッチ、外部公開を追加しない。commit/pushは明示された範囲だけを対象にする。
- **秘匿情報の扱い:** 文書・コミット・PR・ログへ、絶対パス、ユーザー名、認証情報、外部データセット名、生成物のローカル所在を記録しない。必要な作業記録はGit管理外の場所に置く。

## 6. 試行タスク（オンボーディング演習）

> 以下は理解度を確認するための小さな演習です。実行前に作業ツリーがdirtyでないか確認し、結果を「確認済み」または「未検証」として報告してください。

1. `pixi run build`後に、`pixi run python -m pytest tests/test_three_label_backend.py -q`を実行し、M=3のCPU/GPUテスト結果を報告する。
2. `src/densecrf/__init__.py`を読み、`use_gpu=None`時のバックエンド選択条件を説明する。
3. `examples/example_densecrf.py --cpu`を実行し、作成されるexample出力がGit管理対象外であることを`.gitignore`で確認する。

## 7. 運用ルール・変更管理

- **ドキュメント更新時の記載ルール:** 公開API、対応M、CUDA設定、ビルド・テスト手順が変わったら、該当する公開ドキュメントをリポジトリ相対パスだけで更新する。
- **TBDの扱い:** 確認できない事実は`未確認`と明記し、確認元を示す。推測で担当者・承認者・性能値を埋めない。
- **レビュー/承認フロー:** 変更前に対象ファイルを確定し、変更後に`git diff --check`、対象テスト、必要なbuildを実行する。stageはファイルを明示し、commit/push/PRはユーザーの明示指示がある場合だけ行う。
- **その他の運用ルール:** dirty worktreeでは、既存変更と自分の変更を分離する。公開前にprivate情報・絶対パス・認証情報を検索し、生成物と環境ディレクトリをstageしない。

---

### 付録: 参考情報

- **主要リポジトリ/ディレクトリ:** `src/densecrf/`（Python APIと拡張）、`src/densecrf/src/`（バインディング）、`src/densecrf/include/`（header実装）、`tests/`、`examples/`、`docs/`。
- **代表的なコマンド:** `pixi install`、`pixi run build`、`pixi run test`、`pixi run example`、`pixi run lint`、`pixi run typecheck`。実行済みかは各作業のログで確認する。
- **依存ライブラリ:** Python 3.10以上3.12未満、NumPy、pybind11、setuptools、CUDA toolchain（GPUビルド時）。詳細は`pixi.toml`と`setup.py`を参照。
- **連絡先/責任者:** 未確認。Git履歴、issue、または依頼者が指定する連絡経路を正とする。

> ※テンプレートは必要に応じて拡張・縮退して構いません。記入済みのドキュメントはバージョン管理してください。
