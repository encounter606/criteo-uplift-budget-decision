import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COVERAGE_RESULT = PROJECT_ROOT / 'outputs/coverage_test.json'
POLICY = 'conversion_highest'
MARGINS = (50, 100, 200, 600)
SCENARIOS = (
    ('base', 100, 1200, 200, 0.70),
    ('auction_price_spike', 100, 5500, 200, 0.70),
    ('high_margin', 600, 1200, 200, 0.70),
)


def effect(entry):
    return (entry['per_10k_selected'], *entry['ci95_per_10k_selected'])


def net_contribution(values, margin, cost, retained_effect=1.0):
    return tuple(value * margin * retained_effect - cost for value in values)


def format_interval(values):
    point, low, high = values
    return f'{point:,.0f} [{low:,.0f}, {high:,.0f}]'


def main():
    data = json.loads(COVERAGE_RESULT.read_text(encoding='utf-8'))
    if data['marginal_band_pct'] != [20, 50]:
        raise ValueError('Expected a separately estimated 20%-50% marginal band')
    segments = {
        'top_20': effect(data['cumulative'][POLICY]['20']),
        'next_30': effect(data['marginal'][POLICY]),
    }

    print('CNY per 10,000 selected users; brackets are approximate 95% intervals.')
    print('\nBreak-even cost:')
    for margin in MARGINS:
        values = [format_interval(net_contribution(gap, margin, 0)) for gap in segments.values()]
        print(f'Margin {margin:>3}: top_20 {values[0]}; next_30 {values[1]}')

    print('\nNet contribution by scenario (A = auction, L = low-cost, stop = 0):')
    for scenario, margin, auction_cost, low_cost, retained in SCENARIOS:
        print(f'{scenario}: margin={margin}, auction={auction_cost}, low_cost={low_cost}, retention={retained:.0%}')
        for segment, gap in segments.items():
            auction = net_contribution(gap, margin, auction_cost)
            low = net_contribution(gap, margin, low_cost, retained)
            print(f'  {segment}: A {format_interval(auction)}; L {format_interval(low)}')

    top_point, top_low, _ = segments['top_20']
    next_point, _, _ = segments['next_30']
    _, margin, _, low_cost, retained = SCENARIOS[0]
    print('\nDecision thresholds:')
    print(f'Top 20%, auction vs. stop: point {margin * top_point:,.2f}; lower-bound threshold {margin * top_low:,.2f}')
    switch_prices = tuple(low_cost + (1 - retained) * margin * gap for gap in segments['top_20'])
    print(f'Top 20%, auction vs. low-cost: auction price at equality {format_interval(switch_prices)}')
    print(f'Next 30%, low-cost vs. stop: margin at equality {low_cost / (retained * next_point):,.2f} CNY per incremental conversion')
    print(f'Next 30%, low-cost cost ceiling at margin {margin}: {next_point * margin * retained:,.2f}')


if __name__ == '__main__':
    main()
