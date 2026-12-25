import os, matplotlib; matplotlib.use("Agg")
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs("eq", exist_ok=True)
import matplotlib.pyplot as plt
plt.rcParams.update({"mathtext.fontset":"cm","font.family":"DejaVu Sans"})
E={
"f1":[r"$I_i \;=\; \left(\sum_{v}\;\sum_{p} \alpha_i(p)\,T_i(p)\right)\cdot\left(\frac{V_i}{V_{\mathrm{ref}}}\right)^{\beta},\qquad \beta=0.1$"],
"f2":[r"$\mathrm{votes}_i(c) \;=\; \sum_{v} a_{iv}\cdot\mathbf{1}\!\left[\,S_v(\pi_v(\mu_i)) = c\,\right],\qquad c_i=\mathrm{argmax}_c\ \mathrm{votes}_i(c)$",
      r"$q_i=\frac{\mathrm{votes}_i(c_i)}{\sum_c \mathrm{votes}_i(c)},\qquad o_i = 1\ \ \mathrm{if}\ c_i\ \mathrm{is\ a\ thing\ class,\ else}\ 0$"],
"f3":[r"$s_i \;=\; I_i\cdot \omega_i,\qquad \omega_i=0.5\ (o_i=1),\ \ \omega_i=1\ (o_i=0),\qquad \mathrm{order}=\mathrm{argsort}(-s)$",
      r"$L_k=\left\{\,\mathrm{order}[j]\;:\;\frac{kM}{4}\leq j<\frac{(k+1)M}{4}\right\},\qquad k=0,1,2,3$"],
"f4":[r"$B \;=\; \bigcup_{k=0}^{3}\ \mathrm{Top}_{n_k}\!\left(L_k\ \mathrm{by}\ I\right),\qquad n_k=\mathrm{round}(\rho\,|L_k|),\qquad \rho=0.1$"],
"f45":[r"$B \;=\; \bigcup_{k=0}^{3}\ \mathrm{Top}_{n_k}\!\left(L_k\ \mathrm{by}\ I\right),\qquad n_k=\mathrm{round}(\rho\,|L_k|),\qquad \rho=0.1$", r"$t_i \;=\; \frac{r_i}{R},\qquad R = M-|B|,\qquad i\notin B,\qquad t_i\in[0,1)$"],
"f5":[r"$t_i \;=\; \frac{r_i}{R},\qquad R = M-|B|,\qquad i\notin B,\qquad t_i\in[0,1)$"],
"f6":[r"$\tau_i \;=\; \frac{t_i}{W_i},\qquad W_i = 1+(w-1)\,o_i,\qquad \mathrm{send\ in\ increasing}\ \tau$"],
"f7":[r"$\mathrm{(a)}\ \ W_i = 1+(w-1)\,o_i\,q_i \qquad\qquad \mathrm{(b)}\ \ \tau_i=t_i^{\,p}\ (o_i=1),\ \ \tau_i=t_i\ (o_i=0)\ \ \Leftrightarrow\ \ w(t)=t^{\,1-p}$"],
"f8":[r"$n(b) \;=\; \lfloor\, b\cdot M\,\rfloor,\qquad \mathrm{sent}=\mathrm{first}\ n(b)\ \mathrm{of\ the\ order},\qquad \mathrm{unsent:}\ \ \mathrm{opacity\ logit}=-50$"],
"f9":[r"$w^{*} \;=\; \mathrm{argmax}_{\,w\,\in\,\{1,2,4,8,\infty\}}\ Q_{\mathrm{obj}}(w)\qquad \mathrm{s.t.}\qquad Q_{\mathrm{whole}}(w)\ \geq\ Q_{\mathrm{whole}}(\mathrm{LapisGS})$",
      r"$Q(w)=\frac{1}{10}\sum_{b\,\in\,\{5\%,10\%,\ldots,50\%\}} \mathrm{PSNR}(w,b)$"],
"f10":[r"$\mathrm{MSE}_m=\frac{1}{|m|}\sum_{p\in m}\left(x_p-y_p\right)^2,\qquad \mathrm{PSNR}_m=10\log_{10}\frac{1}{\mathrm{MSE}_m},\qquad \mathrm{LPIPS}_m=\frac{1}{|m|}\sum_{p\in m}D(p)$",
       r"$+\Delta\ \mathrm{dB}\ \Rightarrow\ \mathrm{error}\times 10^{-\Delta/10}$"],
}
for k,lines in E.items():
    n=len(lines); f=plt.figure(figsize=(12,0.95*n+0.15))
    for j,l in enumerate(lines):
        f.text(0.01,1-(j+0.55)/n,l,fontsize=24 if n==1 else 22,va="center",ha="left",color="#191919")
    f.savefig(f"eq/{k}.png",dpi=200,bbox_inches="tight",pad_inches=0.08,facecolor="white"); plt.close(f)
print("ok")
