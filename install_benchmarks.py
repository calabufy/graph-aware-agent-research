#!/usr/bin/env python3
"""Download pinned benchmark sources and install available Python dependencies."""
import argparse
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = {
    'BFCL': ('ShishirPatil/gorilla', '6ea57973c7a6097fd7c5915698c54c17c5b1b6c8', 'berkeley-function-call-leaderboard'),
    'GABench': ('tanjjjjrr/GABench', 'a0b6d0b628a8facc8176dee9aed6c02aab2a45ab', ''),
    'STaRK-MAG': ('snap-stanford/stark', 'b246b9490b1dc216892ce78303140014506932c1', ''),
    'WorFBench': ('zjunlp/WorFBench', '38a6455557128dffceae9a08ffd745f04a4a9d03', ''),
}
GRAPH_REV = 'be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7'


def download(url, destination):
    print(f'Загрузка: {url}', flush=True)
    with urllib.request.urlopen(url, timeout=120) as response, destination.open('wb') as output:
        shutil.copyfileobj(response, output)


def source(name, repo, revision, subdir):
    destination = ROOT / 'benchmarks' / name / 'upstream'
    if destination.exists():
        print(f'{name}: upstream уже существует, пропускаем загрузку')
        return
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        archive = temp / 'source.tar.gz'
        download(f'https://codeload.github.com/{repo}/tar.gz/{revision}', archive)
        with tarfile.open(archive, 'r:gz') as tar:
            # Reject symlinks and paths outside the temporary directory.
            for member in tar.getmembers():
                target = (temp / member.name).resolve()
                if not target.is_relative_to(temp.resolve()) or member.issym() or member.islnk():
                    raise ValueError(f'Небезопасный элемент архива: {member.name}')
            tar.extractall(temp)
        extracted = next(p for p in temp.iterdir() if p.is_dir())
        shutil.move(str(extracted / subdir), str(destination))


def graphwalks():
    directory = ROOT / 'benchmarks' / 'GraphWalks' / 'upstream'
    directory.mkdir(parents=True, exist_ok=True)
    for filename in ('README.md', 'graphwalks_128k_and_shorter.parquet', 'graphwalks_256k_to_1mil.parquet'):
        target = directory / filename
        if not target.exists():
            partial = target.with_suffix(target.suffix + '.part')
            try:
                download(f'https://huggingface.co/datasets/openai/graphwalks/resolve/{GRAPH_REV}/{filename}', partial)
                partial.replace(target)
            finally:
                partial.unlink(missing_ok=True)


def install(name, args):
    env = ROOT / 'benchmarks' / name / '.venv'
    print(f'Установка зависимостей {name}', flush=True)
    venv.create(env, with_pip=True)
    python = env / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    subprocess.run([str(python), '-m', 'pip', 'install', *args], check=True)
    subprocess.run([str(python), '-m', 'pip', 'check'], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Проверить структуру и показать действия без установки')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 11):
        sys.exit('Требуется Python 3.11. Установите его и повторите запуск.')
    if args.check:
        for name, (repo, rev, subdir) in SOURCES.items():
            print(f'{name}: {repo}@{rev} {subdir}')
        print(f'GraphWalks: данные Hugging Face @{GRAPH_REV}')
        print('Отдельные окружения: BFCL, STaRK-MAG, WorFBench, GraphWalks')
        return
    errors = []
    for name, spec in SOURCES.items():
        try:
            source(name, *spec)
        except Exception as exc:
            errors.append(f'{name}: загрузка: {exc}')
    try:
        graphwalks()
    except Exception as exc:
        errors.append(f'GraphWalks: загрузка: {exc}')
    jobs = {
        'BFCL': [str(ROOT / 'benchmarks/BFCL/upstream')],
        'STaRK-MAG': [str(ROOT / 'benchmarks/STaRK-MAG/upstream')],
        # The upstream requirements also list collections, itertools and re,
        # which are Python standard-library modules, not pip packages.
        'WorFBench': ['sentence-transformers', 'openai', 'retry', 'networkx'],
        'GraphWalks': ['pandas', 'pyarrow'],
    }
    for name, packages in jobs.items():
        if name != 'GraphWalks' and not (ROOT / 'benchmarks' / name / 'upstream').is_dir():
            errors.append(f'{name}: установка пропущена, исходники отсутствуют')
            continue
        try:
            install(name, packages)
        except (OSError, subprocess.CalledProcessError) as exc:
            errors.append(f'{name}: установка: {exc}')
    print('\nGABench: исходники загружены, но Docker-среда требует ручной настройки: в Dockerfile указан базовый образ sandbox_xxx:latest.')
    print('STaRK-MAG: данные MAG и эмбеддинги нужно получить отдельно по инструкции benchmarks/STaRK-MAG/README.md.')
    print('Для запуска оценок дополнительно могут потребоваться модель, API-ключи и другие компоненты.')
    if errors:
        print('\nОшибки:')
        for error in errors:
            print('-', error)
        sys.exit(1)
    print('\nУстановка доступных компонентов завершена.')


if __name__ == '__main__':
    main()
