"""Regenera somente as três figuras modulares de Fama selecionadas."""
from geradores_series import gerar_series_fama
from plot_acfs import gerar_plot_acfs
from plot_integracao_impulso import gerar_plot_integracao_impulso
from plot_acf_pacf_memorias import gerar_plot_acf_pacf_memorias

def main():
    series = gerar_series_fama()
    gerar_plot_acfs(series)
    gerar_plot_integracao_impulso(series)
    gerar_plot_acf_pacf_memorias()

if __name__ == "__main__":
    main()
