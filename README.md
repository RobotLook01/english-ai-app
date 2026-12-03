# english-ai-app　AI英会話教材
追加料金ゼロ（既存の$7プラン内）で、C#（ASP.NET Core）と Python（Streamlit）という異なる言語の2つのWebアプリをRenderでは1つのコンテナ・1つのドメイン配下で同居させる構成です。
この構成は、「リバースプロキシ（YARP）によるマイクロサービス統合」「マルチステージDockerビルド」「C#とPythonの共存運用」という実践的なインフラ設計です。

## 今後の運用のワンポイント
１）まず、Python側（english-ai-app）のコードを更新したとき：GitHubにプッシュします。<BR/>
２）次に、Renderの CompanyOrgSystem ダッシュボード右上の 「Manual Deploy」＞「Clear build cache & deploy」 を押します。<BR/>
３）そうすると、最新の english-ai-app が取り込まれます。<BR/>
　（Deploy latest commit だけだとDockerのキャッシュが効いて古いままになることがあるため、Python側を更新した際はキャッシュクリア付きがおすすめです）<BR/>
