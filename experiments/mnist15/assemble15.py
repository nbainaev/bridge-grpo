"""Join the interpretation, audited protocol, and exhaustive numerical appendix."""
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def nested(text):
    return '\n'.join('#'+line if line.startswith('#') else line for line in text.splitlines())

def main():
    findings=(ROOT/'findings15.md').read_text()
    protocol=(ROOT/'report_protocol15.md').read_text()
    numerical=(ROOT/'results/numerical15.md').read_text()
    report='# MNIST15 — полный отчёт CPU-пилота\n\n22 декабря 2026 года.\n\n'+findings+'\n\n'+nested(protocol)+'\n\n'+nested(numerical)
    report+='\n\n## Воспроизведение и приложения\n\nКоманды и структура: [README.md](README.md). Полная математическая спецификация: [methods15.md](methods15.md). Исходный архив и checkpoint не переобучались; в комплект включены original offline inputs, small model weights, код, configs, scalar results и графики. Сгенерированные raw trajectories/endpoints/reference caches исключены.\n'
    assert '<!-- TODO' not in report
    (ROOT/'mnist15.md').write_text(report)
    print('Wrote mnist15.md:',len(report),'characters')

if __name__=='__main__':main()
