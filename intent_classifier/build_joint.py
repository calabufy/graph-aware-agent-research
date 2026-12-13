"""Generate a deterministic Russian synthetic intent pilot with matched wording variants."""
import json
from itertools import permutations
from pathlib import Path
from random import Random

ACTIONS = {
    'read_graph': ['покажи входы узла обучения', 'найди в графе все циклы', 'перечисли связи узла импорта', 'проверь, есть ли путь от загрузки до отчёта', 'выведи список узлов без входящих связей'],
    'modify_graph': ['добавь узел проверки данных', 'переименуй узел отчёта в «Итоги»', 'вставь фильтр после загрузки', 'подключи экспорт к выходу модели', 'убери из схемы узел визуализации'],
    'configure_model': ['ограничь глубину деревьев шестью уровнями', 'установи число деревьев равным 250', 'уменьши шаг обучения вдвое', 'поставь batch size 64', 'включи раннюю остановку'],
    'run_pipeline': ['запусти обучение', 'выполни весь пайплайн', 'повтори последний запуск', 'запусти расчёт на тестовой выборке', 'переобучи модель'],
    'analyze_results': ['сравни F1 двух последних запусков', 'разбери ошибки последнего прогона', 'выясни, почему на тесте упала полнота', 'оцени качество по сохранённой матрице ошибок', 'сравни время обучения за последние три запуска'],
    'consult': ['объясни смысл регуляризации', 'расскажи, как работает кросс-валидация', 'объясни разницу между precision и recall', 'расскажи, зачем нормировать признаки', 'объясни, когда полезен бустинг'],
    'solve_ml_task': ['спрогнозируй продажи на неделю', 'разбей клиентов на сегменты по покупкам', 'предскажи отток подписчиков', 'выяви аномалии в показаниях датчиков', 'классифицируй отзывы по тональности'],
    'other': ['закажи такси до вокзала', 'переведи меню на английский', 'напиши поздравление с юбилеем', 'сколько минут в сутках?', 'составь список продуктов на ужин'],
}


def upper(s):
    return s[0].upper() + s[1:]


def variants(steps):
    first, *rest = steps
    yield 'direct', upper(first + ', затем ' + ', после этого '.join(rest) + '.')
    yield 'reverse', upper(steps[-1]) + '. ' + ' '.join('Но перед этим ' + s + '.' for s in reversed(steps[:-1]))
    if len(steps) == 2:
        yield 'context', 'Вчера я поменял схему и запустил обучение. Сегодня сначала ' + first + ', а уже потом ' + rest[0] + '.'
    else:
        yield 'mixed', upper(rest[0]) + ', но сначала ' + first + '. Когда оба действия будут завершены, ' + ', потом '.join(rest[1:]) + '.'


def generate():
    rng = Random(486)
    for label, texts in ACTIONS.items():
        for i, text in enumerate(texts):
            yield f'{label}-{i}', 'single', upper(text) + ('' if text.endswith('?') else '.'), [label]
    labels = list(ACTIONS)[:-1]
    for n in (2, 3, 4):
        for i, order in enumerate(rng.sample(list(permutations(labels, n)), 40)):
            steps = [rng.choice(ACTIONS[k]) for k in order]
            for group, text in variants(steps):
                yield f'{n}-{i:02}', group, text, list(order)


if __name__ == '__main__':
    rows = [dict(benchmark='SMILE-Joint-RU', source='synthetic_v1', id=f'{case}-{group}',
                 scenario=case, variant=group, request=text, gold_intents=gold)
            for case, group, text, gold in generate()]
    assert len({r['request'] for r in rows}) == len(rows) == 400
    Random(15).shuffle(rows)
    with Path(__file__).with_name('joint_ru.jsonl').open('w', encoding='utf8') as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
