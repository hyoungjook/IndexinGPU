from evaluate import *
from constants import *
import matplotlib.legend_handler as mlegh
import matplotlib.lines as mline
import matplotlib.patches as mpatch
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import math
import statistics

GPU_VM_HOURLY_PRICE = 3.673
CPU_VM_HOURLY_PRICE = 3.648
#CPU_BASELINE_ADJUST = GPU_VM_HOURLY_PRICE / CPU_VM_HOURLY_PRICE
CPU_BASELINE_ADJUST = 1

INDEX_LABELS = {
    IndexType.gpu_masstree: "GPUMasstree",
    IndexType.gpu_chainhashtable: "GPUChainHT",
    IndexType.gpu_cuckoohashtable: "GPUCuckooHT",
    IndexType.gpu_extendhashtable: "GPUExtendHT",
    IndexType.gpu_blink_tree: "GPUBtree",
    IndexType.gpu_dycuckoo: "DyCuckoo",
    IndexType.gpu_cuco_static: "CuCollections",
    IndexType.cpu_art: "ART",
    IndexType.cpu_masstree: "Masstree",
    IndexType.cpu_libcuckoo: "libcuckoo",
    IndexType.cpu_onetbb: "oneTBB",
}
INDEX_STYLES = {
    IndexType.gpu_masstree: {"color": "#0B6E4F", "marker": "o", "linestyle": "-"},
    IndexType.gpu_chainhashtable: {"color": "#D1495B", "marker": "s", "linestyle": "-"},
    IndexType.gpu_cuckoohashtable: {"color": "#00798C", "marker": "^", "linestyle": "-"},
    IndexType.gpu_extendhashtable: {"color": "#EDAE49", "marker": "D", "linestyle": "-"},
    IndexType.gpu_blink_tree: {"color": "#9C6644", "marker": "<", "linestyle": ":"},
    IndexType.gpu_dycuckoo: {"color": "#3B60E4", "marker": "h", "linestyle": ":"},
    IndexType.gpu_cuco_static: {"color": "#E43BCD", "marker": ">", "linestyle": ":"},
    IndexType.cpu_art: {"color": "#5C4D7D", "marker": "P", "linestyle": "--"},
    IndexType.cpu_masstree: {"color": "#6C9A8B", "marker": "X", "linestyle": "--"},
    IndexType.cpu_libcuckoo: {"color": "#8F2D56", "marker": "v", "linestyle": "--"},
    IndexType.cpu_onetbb: {"color": "#2A9D8F", "marker": "8", "linestyle": "--"},
}
HATCH_STYLES = {
    IndexType.gpu_masstree: 'oo',
    IndexType.gpu_cuckoohashtable: '**',
    IndexType.gpu_chainhashtable: '++',
    IndexType.gpu_extendhashtable: 'xx',
    IndexType.cpu_art: '///',
    IndexType.cpu_masstree: '\\\\\\',
    IndexType.cpu_libcuckoo: '...',
    IndexType.cpu_onetbb: '|||',
}
EXTRA_COLORS = [
    "#3B60E4", "#00798C", "#8F2D56", "#0B6E4F", "#EDAE49", "#D1495B",
]

def _convert_mops_to_bops(values, index_type):
    bops = [None if v is None else v / 1000 for v in values]
    if index_type in INDEX_TYPES_CPU_BASELINE:
        bops = [v * CPU_BASELINE_ADJUST for v in bops]
    return bops

def _compute_avg_min_max_from_raw(raw_values):
    assert len(raw_values) >= 10
    average = sum(raw_values) / len(raw_values)
    percentiles = statistics.quantiles(raw_values, n=100)
    cutoff_percent = 10
    return {'avg': average,
            'min': percentiles[cutoff_percent-1],
            'max': percentiles[100-cutoff_percent-1]}

def _record_max_tput(index_type, avg_tputs, max_tputs):
    for i in range(len(avg_tputs)):
        if max_tputs[i] is None or avg_tputs[i] > max_tputs[i][0]:
            max_tputs[i] = (avg_tputs[i], index_type.name)

def _add_throughput_error_bars(ax, xdata, avg_values, min_values, max_values, *, color, for_barplot=False):
    # Some throughput plots include placeholders (for example OOM entries), so skip
    # error bars when parsed min/max values are unavailable for those points.
    if min_values is None or max_values is None:
        return
    error_xdata = []
    error_ydata = []
    lower_errors = []
    upper_errors = []
    for xvalue, avg_value, min_value, max_value in zip(xdata, avg_values, min_values, max_values):
        if avg_value is None or min_value is None or max_value is None:
            continue
        error_xdata.append(xvalue)
        error_ydata.append(avg_value)
        lower_errors.append(max(avg_value - min_value, 0))
        upper_errors.append(max(max_value - avg_value, 0))
    if not error_xdata:
        return
    ax.errorbar(
        error_xdata, error_ydata,
        yerr=[lower_errors, upper_errors],
        fmt='none',
        ecolor=color,
        elinewidth=1,
        capsize=5 if for_barplot else 3,
        capthick=1,
        zorder=4,
    )

def _make_fixed_plot_area_figure(plot_width, plot_height, *, include_xlabel=False, include_ylabel=False):
    # Keep the drawable axes area fixed and grow the outer figure only when labels are present.
    left_margin = 0.56 if include_ylabel else 0.32
    bottom_margin = 0.42 if include_xlabel else 0.25
    right_margin = 0.08
    top_margin = 0.06
    fig_width = left_margin + plot_width + right_margin
    fig_height = bottom_margin + plot_height + top_margin
    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_axes([
        left_margin / fig_width,
        bottom_margin / fig_height,
        plot_width / fig_width,
        plot_height / fig_height,
    ])
    return fig, ax

def _save_grouped_legend_pdf(legend_groups, output_file):
    group_order = ['ours', 'gpu_baseline', 'cpu_baseline']
    group_names = {
        'ours': 'This Paper',
        'gpu_baseline': 'GPU Baselines',
        'cpu_baseline': 'CPU Baselines',
    }
    ncols = 2
    group_rows = {
        group: max(1, (len(legend_groups[group]['labels']) + ncols - 1) // ncols)
        for group in group_order
    }
    legend_width = 2.95
    legend_height = legend_width * 2.3 / 3
    fig, axes = plt.subplots(3, 1,
        figsize=(legend_width, legend_height),
        gridspec_kw={
            'height_ratios': [
                group_rows[group] + (0.95 if group_rows[group] == 1 else 0.55)
                for group in group_order
            ]
        },
    )
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.025, top=0.975, hspace=0.02)
    for ax, group_name in zip(axes, group_order):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        frame = mpatch.FancyBboxPatch(
            (0.01, 0.03), 0.98, 0.94,
            boxstyle='round,pad=0.012,rounding_size=0.02',
            linewidth=1,
            edgecolor='#cccccc',
            facecolor='white',
            transform=ax.transAxes,
            clip_on=False,
        )
        ax.add_patch(frame)
        rows = group_rows[group_name]
        ax.text(
            0.5, 0.78 if rows == 1 else 0.86, group_names[group_name],
            ha='center', va='center',
            fontsize=10, fontweight='bold',
            transform=ax.transAxes,
        )
        row_centers = [0.36] if rows == 1 else [
            0.54 - row * (0.34 / (rows - 1)) for row in range(rows)
        ]
        col_centers = [0.25, 0.75]
        for idx, (handle, label) in enumerate(zip(
            legend_groups[group_name]['handles'],
            legend_groups[group_name]['labels'],
        )):
            row = idx % rows
            col = idx // rows
            x = col_centers[col]
            if rows == 1:
                line_y = 0.53
                text_y = 0.20
            else:
                line_y = row_centers[row] + 0.085
                text_y = row_centers[row] - 0.085
            ax.plot(
                [x - 0.15, x, x + 0.15],
                [line_y, line_y, line_y],
                color=handle.get_color(),
                linestyle=handle.get_linestyle(),
                linewidth=handle.get_linewidth(),
                marker=handle.get_marker(),
                markersize=handle.get_markersize(),
                markerfacecolor=handle.get_markerfacecolor(),
                markeredgecolor=handle.get_markeredgecolor(),
                markevery=[1],
                transform=ax.transAxes,
                clip_on=False,
            )
            ax.text(
                x, text_y, label,
                ha='center', va='center',
                fontsize=10,
                transform=ax.transAxes,
            )
    fig.savefig(output_file, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)

def key_length_plots(configs_and_results, plot_file_prefix, cpu_input_plot=False):
    tputs = {}
    all_index_types = INDEX_TYPES_ROBUST + INDEX_TYPES_GPU_BASELINE + INDEX_TYPES_CPU_BASELINE
    for index_type in all_index_types:
        tputs[index_type] = {}
        result_types = [ResultType.lookup, ResultType.insert, ResultType.delete]
        if index_type in IS_INDEX_TYPE_SUPPORT_UPDATE:
            result_types.append(ResultType.update)
        if index_type in IS_INDEX_TYPE_SUPPORT_MIX:
            result_types.append(ResultType.mixed)
        if index_type in IS_INDEX_TYPE_ORDERED:
            result_types.append(ResultType.scan)
        key_lengths = [l for l in EXP_KEY_LENGTHS if DO_TEST_FOR_INDEX_TYPE(index_type, l)]
        for result_type in result_types:
            tputs[index_type][result_type] = {
                'avg': [], 'min': [], 'max': []
            }
            for key_length in key_lengths:
                desired_config = {
                    ConfigType.index_type: index_type,
                    ConfigType.max_keys: DEFAULT_MAXKEY_LONG,
                    ConfigType.keylen_prefix: 0,
                    ConfigType.keylen_min: key_length,
                    ConfigType.keylen_max: key_length,
                    ConfigType.valuelen_min: DEFAULT_VALUE_LENGTH_OVERVIEW,
                    ConfigType.valuelen_max: DEFAULT_VALUE_LENGTH_OVERVIEW,
                }
                if cpu_input_plot and index_type in INDEX_TYPES_ROBUST + INDEX_TYPES_GPU_BASELINE:
                    desired_config[ConfigType.use_pinned_host_memory] = 1
                if result_type == ResultType.lookup:
                    desired_config[ConfigType.num_lookups] = DEFAULT_BATCH_SIZE
                elif result_type in [ResultType.insert, ResultType.delete]:
                    desired_config[ConfigType.num_insdel] = DEFAULT_BATCH_SIZE
                elif result_type == ResultType.mixed:
                    desired_config[ConfigType.num_mixed] = DEFAULT_BATCH_SIZE
                    desired_config[ConfigType.mix_read_ratio] = DEFAULT_MIX_READ_RATIO
                elif result_type == ResultType.scan:
                    desired_config[ConfigType.num_scans] = DEFAULT_SCAN_BATCH_SIZE
                    desired_config[ConfigType.scan_count] = DEFAULT_SCAN_COUNT
                elif result_type == ResultType.update:
                    desired_config[ConfigType.num_updates] = DEFAULT_BATCH_SIZE
                result = filter(configs_and_results, desired_config, result_type)
                processed_result = _compute_avg_min_max_from_raw(result[result_type.name]['raw'])
                for metric_type in ['avg', 'min', 'max']:
                    tputs[index_type][result_type][metric_type].append(processed_result[metric_type])
    # plot
    key_lengths_bytes = [4 * l for l in EXP_KEY_LENGTHS]
    legends = {
        'ours': {'handles': [], 'labels': []},
        'gpu_baseline': {'handles': [], 'labels': []},
        'cpu_baseline': {'handles': [], 'labels': []},
    }
    def get_index_group(index_type):
        if index_type in INDEX_TYPES_ROBUST:
            return 'ours'
        if index_type in INDEX_TYPES_GPU_BASELINE:
            return 'gpu_baseline'
        if index_type in INDEX_TYPES_CPU_BASELINE:
            return 'cpu_baseline'
        assert False
    tree_indexes = [i for i in all_index_types if i in IS_INDEX_TYPE_ORDERED]
    hashtable_indexes = [i for i in all_index_types if i not in IS_INDEX_TYPE_ORDERED and i != IndexType.gpu_cuco_static]
    plot_spec = [
        (tree_indexes, ResultType.lookup, False, True),
        (tree_indexes, ResultType.insert, False, False),
        (tree_indexes, ResultType.update, False, False),
        (tree_indexes, ResultType.delete, False, False),
        (tree_indexes, ResultType.mixed, False, False),
        (tree_indexes, ResultType.scan, False, False),
        (hashtable_indexes, ResultType.lookup, True, True),
        (hashtable_indexes, ResultType.insert, True, False),
        (hashtable_indexes, ResultType.update, True, False),
        (hashtable_indexes, ResultType.delete, True, False),
        (hashtable_indexes, ResultType.mixed, True, False),
    ]
    plot_names = [
        'tree-lookup', 'tree-insert', 'tree-update', 'tree-delete', 'tree-mixed', 'tree-scan',
        'ht-lookup', 'ht-insert', 'ht-update', 'ht-delete', 'ht-mixed'
    ]
    for idx, (index_types, result_type, set_xlabel, set_ylabel) in enumerate(plot_spec):
        fig, ax = _make_fixed_plot_area_figure(2, 1.3,
            include_xlabel=set_xlabel,
            include_ylabel=set_ylabel,
        )
        our_max = [None for _ in range(len(EXP_KEY_LENGTHS))]
        gpu_baseline_max = [None for _ in range(len(EXP_KEY_LENGTHS))]
        cpu_baseline_max = [None for _ in range(len(EXP_KEY_LENGTHS))]
        ylim_top = 0
        for index_type in index_types:
            if result_type not in tputs[index_type]:
                continue
            avg_values = _convert_mops_to_bops(tputs[index_type][result_type]['avg'], index_type)
            min_values = _convert_mops_to_bops(tputs[index_type][result_type]['min'], index_type)
            max_values = _convert_mops_to_bops(tputs[index_type][result_type]['max'], index_type)
            if index_type in INDEX_TYPES_ROBUST:
                _record_max_tput(index_type, avg_values, our_max)
            elif index_type in INDEX_TYPES_GPU_BASELINE:
                _record_max_tput(index_type, avg_values, gpu_baseline_max)
            else:
                _record_max_tput(index_type, avg_values, cpu_baseline_max)
            ydata = avg_values.copy()
            ylim_top = max(ylim_top, max(ydata))
            markevery = range(len(ydata))
            if len(markevery) == 1:
                ydata.append(0)
            xdata = key_lengths_bytes[0:len(ydata)]
            if len(markevery) == 1:
                xdata[-1] = xdata[-2] + 1
            index_label = INDEX_LABELS[index_type]
            line, = ax.plot(
                xdata, ydata,
                label=index_label,
                markevery=markevery,
                linewidth=2, markersize=6,
                **INDEX_STYLES[index_type]
            )
            _add_throughput_error_bars(
                ax,
                xdata[0:len(avg_values)],
                avg_values,
                min_values,
                max_values,
                color=INDEX_STYLES[index_type]['color']
            )
            if len(markevery) == 1:
                ax.text(xdata[1], ydata[1], "X", fontsize=10, color='red', fontweight='bold', ha='center', va='center', zorder=10)
            #if index_type in IS_INDEX_TYPE_ORDERED:
            #    index_label = f'[Tree] {index_label}'
            #else:
            #    index_label = f'[HT] {index_label}'
            if index_label not in legends[get_index_group(index_type)]['labels']:
                legends[get_index_group(index_type)]['labels'].append(index_label)
                legends[get_index_group(index_type)]['handles'].append(line)
        if plot_names[idx].startswith('ht-'):
            cuco_index_type = IndexType.gpu_cuco_static
            cuco_avg_values = _convert_mops_to_bops(
                tputs[cuco_index_type][result_type]['avg'], cuco_index_type
            )
            cuco_min_values = _convert_mops_to_bops(
                tputs[cuco_index_type][result_type]['min'], cuco_index_type
            )
            cuco_max_values = _convert_mops_to_bops(
                tputs[cuco_index_type][result_type]['max'], cuco_index_type
            )
            _record_max_tput(cuco_index_type, cuco_avg_values, gpu_baseline_max)

            cuco_xdata = [4, 8, 9]
            inset_ax = ax.inset_axes([0.6, 0.65, 0.35, 0.3])
            cuco_line, = inset_ax.plot(
                cuco_xdata, cuco_avg_values + [0],
                label=INDEX_LABELS[cuco_index_type],
                linewidth=2, markersize=6,
                markevery=range(2),
                **INDEX_STYLES[cuco_index_type]
            )
            _add_throughput_error_bars(
                inset_ax,
                cuco_xdata,
                cuco_avg_values,
                cuco_min_values,
                cuco_max_values,
                color=INDEX_STYLES[cuco_index_type]['color']
            )
            inset_ax.text(
                9, 0, "X",
                fontsize=10, color='red', fontweight='bold',
                ha='center', va='center', zorder=10
            )
            inset_ylim = (1.1 * max(cuco_avg_values) + 1) // 2 * 2
            inset_ax.set_xlim(left=0, right=20)
            inset_ax.set_ylim(bottom=0, top=inset_ylim)
            inset_ax.set_xticks([0, 10, 20])
            inset_ax.set_yticks([0, inset_ylim // 2, inset_ylim])
            inset_ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
            inset_ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.5)

            cuco_label = INDEX_LABELS[cuco_index_type]
            cuco_group = get_index_group(cuco_index_type)
            if cuco_label not in legends[cuco_group]['labels']:
                legends[cuco_group]['labels'].append(cuco_label)
                legends[cuco_group]['handles'].append(cuco_line)
        if plot_names[idx] == 'ht-mixed':
            ax.set_ylim(bottom = 0, top = ylim_top * 1.4)
        else:
            ax.set_ylim(bottom = 0)
        ax.set_xlim(left = 0)
        _, ymax = ax.get_ylim()
        ytick_candidates = [0.2, 0.5, 1.0]
        for ytick in ytick_candidates:
            num_ticks = int(ymax // ytick)
            if 2 <= num_ticks and num_ticks <= 4:
                yticks = [ytick * x for x in range(num_ticks + 1)]
                break
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
        ax.set_xticks([0, 20, 40, 60])
        ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.5)
        if set_xlabel:
            ax.set_xlabel('Key Length (B)')
        if set_ylabel:
            ax.set_ylabel(r'Throughput ($10^9$/s)')
        fig.savefig(f'{plot_file_prefix}-{plot_names[idx]}.pdf', bbox_inches='tight')
        plt.close(fig)
        for i in range(len(EXP_KEY_LENGTHS)):
            speedup_over_cpu = our_max[i][0] / cpu_baseline_max[i][0]
            speedup_over_gpu = our_max[i][0] / gpu_baseline_max[i][0] if gpu_baseline_max[i] is not None else 0
            print(f'{plot_names[idx]}: key={EXP_KEY_LENGTHS[i]} ' + \
                  f'over cpu: {speedup_over_cpu:.1f} ({our_max[i][1]}, {cpu_baseline_max[i][1]})' + \
                  f'over gpu: {speedup_over_gpu:.1f}')
    _save_grouped_legend_pdf(legends, f'{plot_file_prefix}-legend.pdf')

def cpu_input_plots(configs_and_results, plot_file_prefix):
    tputs = {}
    tree_indexes = [
        IndexType.cpu_art,
        IndexType.cpu_masstree,
        IndexType.gpu_masstree,
    ]
    hashtable_indexes = [
        IndexType.cpu_libcuckoo,
        IndexType.cpu_onetbb,
        IndexType.gpu_cuckoohashtable,
        IndexType.gpu_chainhashtable,
        IndexType.gpu_extendhashtable,
    ]
    plot_spec = [
        ('tree', tree_indexes, [
            ResultType.lookup,
            ResultType.scan,
            ResultType.insert,
            ResultType.update,
            ResultType.delete,
            ResultType.mixed,
        ]),
        ('ht', hashtable_indexes, [
            ResultType.lookup,
            ResultType.insert,
            ResultType.update,
            ResultType.delete,
            ResultType.mixed,
        ]),
    ]

    key_length = 8
    for _, index_types, result_types in plot_spec:
        for index_type in index_types:
            input_locations = [0, 1] if index_type in INDEX_TYPES_ROBUST else [None]
            for input_location in input_locations:
                for result_type in result_types:
                    if result_type == ResultType.update and index_type not in IS_INDEX_TYPE_SUPPORT_UPDATE:
                        tputs[(index_type, input_location, result_type)] = {
                            'avg': 0.0, 'min': 0.0, 'max': 0.0
                        }
                        continue
                    desired_config = {
                        ConfigType.index_type: index_type,
                        ConfigType.max_keys: DEFAULT_MAXKEY_LONG,
                        ConfigType.keylen_prefix: 0,
                        ConfigType.keylen_min: key_length,
                        ConfigType.keylen_max: key_length,
                        ConfigType.valuelen_min: DEFAULT_VALUE_LENGTH_OVERVIEW,
                        ConfigType.valuelen_max: DEFAULT_VALUE_LENGTH_OVERVIEW,
                    }
                    if input_location is not None:
                        desired_config[ConfigType.use_pinned_host_memory] = input_location
                    if result_type == ResultType.lookup:
                        desired_config[ConfigType.num_lookups] = DEFAULT_BATCH_SIZE
                    elif result_type in [ResultType.insert, ResultType.delete]:
                        desired_config[ConfigType.num_insdel] = DEFAULT_BATCH_SIZE
                    elif result_type == ResultType.update:
                        desired_config[ConfigType.num_updates] = DEFAULT_BATCH_SIZE
                    elif result_type == ResultType.mixed:
                        desired_config[ConfigType.num_mixed] = DEFAULT_BATCH_SIZE
                        desired_config[ConfigType.mix_read_ratio] = DEFAULT_MIX_READ_RATIO
                    elif result_type == ResultType.scan:
                        desired_config[ConfigType.num_scans] = DEFAULT_SCAN_BATCH_SIZE
                        desired_config[ConfigType.scan_count] = DEFAULT_SCAN_COUNT
                    result = filter(configs_and_results, desired_config, result_type)
                    tputs[(index_type, input_location, result_type)] = \
                        _compute_avg_min_max_from_raw(result[result_type.name]['raw'])

    legend_handles = {}
    legend_order = [
        IndexType.gpu_masstree, IndexType.cpu_art,
        IndexType.gpu_chainhashtable, IndexType.cpu_masstree,
        IndexType.gpu_cuckoohashtable, IndexType.cpu_libcuckoo,
        IndexType.gpu_extendhashtable, IndexType.cpu_onetbb
    ]
    for plot_name, index_types, result_types in plot_spec:
        fig, ax = _make_fixed_plot_area_figure(3.2, 1.5,
            include_xlabel=False, include_ylabel=(plot_name == 'tree'))
        bar_width = 0.72 / len(index_types)
        bar_spacing = bar_width * 1.2
        group_centers = list(range(len(result_types)))
        bar_offsets = [
            (index_idx - (len(index_types) - 1) / 2) * bar_spacing
            for index_idx in range(len(index_types))
        ]
        plot_top = 0
        for group_center, result_type in zip(group_centers, result_types):
            our_ymax = 0
            our_gpu_ymax = 0
            our_gpu_ymin = math.inf
            baseline_ymax = 0
            our_x = []
            for bar_offset, index_type in zip(bar_offsets, index_types):
                xdata = [group_center + bar_offset]
                color = INDEX_STYLES[index_type]['color']
                input_locations = [0, 1] if index_type in INDEX_TYPES_ROBUST else [None]
                gpu_resident_avg = None
                for input_location in input_locations:
                    result_tputs = tputs[(index_type, input_location, result_type)]
                    avg_values = _convert_mops_to_bops([result_tputs['avg']], index_type)
                    min_values = _convert_mops_to_bops([result_tputs['min']], index_type)
                    max_values = _convert_mops_to_bops([result_tputs['max']], index_type)
                    gpu_resident_input = input_location == 0
                    if input_location == 1:
                        our_ymax = max(our_ymax, avg_values[0])
                        our_x.append(xdata[0])
                    elif input_location == 0:
                        our_gpu_ymax = max(our_gpu_ymax, avg_values[0])
                        our_gpu_ymin = min(our_gpu_ymin, avg_values[0])
                    elif input_location is None:
                        baseline_ymax = max(baseline_ymax, avg_values[0])
                    facecolor = f'{color}33' if gpu_resident_input else 'none'
                    edgecolor = 'none' if gpu_resident_input else color
                    hatch = None if gpu_resident_input else HATCH_STYLES[index_type]
                    linewidth = 0 if gpu_resident_input else (2 if index_type in INDEX_TYPES_ROBUST else 1)
                    ax.bar(
                        xdata, avg_values,
                        width=bar_width,
                        facecolor=facecolor,
                        edgecolor=edgecolor,
                        hatch=hatch,
                        linewidth=linewidth,
                        zorder=2 if gpu_resident_input else 3,
                    )
                    if gpu_resident_input:
                        gpu_resident_avg = avg_values[0]
                    if not gpu_resident_input:
                        _add_throughput_error_bars(
                            ax,
                            xdata,
                            avg_values,
                            min_values,
                            max_values,
                            color=color,
                            for_barplot=True,
                        )
                    if input_location == 1 and gpu_resident_avg > avg_values[0]:
                        bar_center = xdata[0]
                        ax.plot(
                            [bar_center - bar_width / 2, bar_center + bar_width / 2],
                            [gpu_resident_avg, gpu_resident_avg],
                            color=color,
                            linewidth=1,
                            zorder=4,
                        )
                    plot_top = max(plot_top, max_values[0])

                    if input_location is None or input_location == 1:
                        legend_handles[index_type] = mpatch.Patch(
                            facecolor=facecolor,
                            edgecolor=edgecolor,
                            hatch=hatch,
                            linewidth=linewidth,
                        )
            if baseline_ymax > 0 and our_ymax > 0:
                text_y = our_ymax * 1.1 if our_gpu_ymin > our_ymax * 1.8 else our_gpu_ymax * 1.1
                ax.text(sum(our_x) / len(our_x), text_y, f'{our_ymax / baseline_ymax:.1f}x', fontsize=10, ha='center', va='bottom', zorder=10)

        ax.set_ylim(bottom=0, top=plot_top * 1.2)
        xmargin = bar_spacing * len(index_types)
        ax.set_xlim(group_centers[0] - xmargin, group_centers[-1] + xmargin)
        ax.set_xticks(group_centers)
        ax.set_xticklabels([result_type.name for result_type in result_types])
        ax.grid(True, axis='y', which='major', linestyle='--', linewidth=0.6, alpha=0.5)
        if plot_name == 'tree':
            ax.set_ylabel(r'Throughput ($10^9$/s)')
        plt.savefig(f'{plot_file_prefix}-{plot_name}.pdf', bbox_inches='tight')
        plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(5, 0.5), constrained_layout=True)
    ax.legend(
        [legend_handles[i] for i in legend_order],
        [INDEX_LABELS[i] for i in legend_order],
        loc='center',
        ncol=4,
        handlelength=2,
        handletextpad=0.5,
    )
    ax.axis('off')
    plt.savefig(f'{plot_file_prefix}-legend.pdf', bbox_inches='tight')
    plt.close(fig)

def average_slowdown_cpu(configs_and_results):
    slowdowns = []
    all_index_types = INDEX_TYPES_ROBUST
    for index_type in all_index_types:
        result_types = [ResultType.lookup, ResultType.insert, ResultType.delete]
        result_types.append(ResultType.mixed)
        if index_type in IS_INDEX_TYPE_ORDERED:
            result_types.append(ResultType.scan)
        key_lengths = EXP_KEY_LENGTHS
        for result_type in result_types:
            for key_length in key_lengths:
                desired_config = {
                    ConfigType.index_type: index_type,
                    ConfigType.max_keys: DEFAULT_MAXKEY_LONG,
                    ConfigType.keylen_prefix: 0,
                    ConfigType.keylen_min: key_length,
                    ConfigType.keylen_max: key_length,
                }
                if result_type == ResultType.lookup:
                    desired_config[ConfigType.num_lookups] = DEFAULT_BATCH_SIZE
                elif result_type in [ResultType.insert, ResultType.delete]:
                    desired_config[ConfigType.num_insdel] = DEFAULT_BATCH_SIZE
                elif result_type == ResultType.mixed:
                    desired_config[ConfigType.num_mixed] = DEFAULT_BATCH_SIZE
                    desired_config[ConfigType.mix_read_ratio] = DEFAULT_MIX_READ_RATIO
                elif result_type == ResultType.scan:
                    desired_config[ConfigType.num_scans] = DEFAULT_SCAN_BATCH_SIZE
                    desired_config[ConfigType.scan_count] = DEFAULT_SCAN_COUNT
                desired_config[ConfigType.use_pinned_host_memory] = 0
                result = filter(configs_and_results, desired_config, result_type)
                tput_gpu_input = float(result[result_type.name]['avg'])
                desired_config[ConfigType.use_pinned_host_memory] = 1
                result = filter(configs_and_results, desired_config, result_type)
                tput_cpu_input = float(result[result_type.name]['avg'])
                slowdown = tput_gpu_input / tput_cpu_input
                slowdowns.append(slowdown)
    avg_slowdown = sum(slowdowns) / len(slowdowns)
    print(f'average slowdown for cpu inputs: {avg_slowdown}')

def value_length_plots(configs_and_results, plot_file_prefix):
    tputs = {}
    all_index_types = INDEX_TYPES_ROBUST + INDEX_TYPES_GPU_BASELINE + INDEX_TYPES_CPU_BASELINE
    for index_type in all_index_types:
        tputs[index_type] = {}
        result_types = [ResultType.lookup]
        if index_type in IS_INDEX_TYPE_ORDERED:
            result_types.append(ResultType.scan)
        value_lengths = [l for l in EXP_VALUE_LENGTHS if DO_TEST_FOR_INDEX_TYPE_VALUELEN(index_type, l)]
        for result_type in result_types:
            tputs[index_type][result_type] = {
                'avg': [], 'min': [], 'max': []
            }
            for value_length in value_lengths:
                desired_config = {
                    ConfigType.index_type: index_type,
                    ConfigType.max_keys: DEFAULT_MAXKEY_LONG,
                    ConfigType.keylen_prefix: 0,
                    ConfigType.keylen_min: 1,
                    ConfigType.keylen_max: 1,
                    ConfigType.valuelen_min: value_length,
                    ConfigType.valuelen_max: value_length,
                }
                if result_type == ResultType.lookup:
                    desired_config[ConfigType.num_lookups] = DEFAULT_BATCH_SIZE
                elif result_type == ResultType.scan:
                    desired_config[ConfigType.num_scans] = DEFAULT_SCAN_BATCH_SIZE
                    desired_config[ConfigType.scan_count] = DEFAULT_SCAN_COUNT
                result = filter(configs_and_results, desired_config, result_type)
                processed_result = _compute_avg_min_max_from_raw(result[result_type.name]['raw'])
                for metric_type in ['avg', 'min', 'max']:
                    tputs[index_type][result_type][metric_type].append(processed_result[metric_type])
    # plot
    value_lengths_bytes = [4 * l for l in EXP_VALUE_LENGTHS]
    tree_indexes = [i for i in all_index_types if i in IS_INDEX_TYPE_ORDERED]
    hashtable_indexes = [i for i in all_index_types if i not in IS_INDEX_TYPE_ORDERED and i != IndexType.gpu_cuco_static]
    plot_spec = [
        (tree_indexes, ResultType.lookup),
        (tree_indexes, ResultType.scan),
        (hashtable_indexes, ResultType.lookup),
    ]
    plot_names = [
        'tree-lookup', 'tree-scan', 'ht-lookup'
    ]
    legend_indexes = [
        IndexType.gpu_masstree, IndexType.cpu_art, IndexType.gpu_blink_tree,
        IndexType.gpu_chainhashtable, IndexType.cpu_masstree, IndexType.gpu_dycuckoo,
        IndexType.gpu_cuckoohashtable, IndexType.cpu_libcuckoo, IndexType.gpu_cuco_static,
        IndexType.gpu_extendhashtable, IndexType.cpu_onetbb
    ]
    legend_handles = {}
    for idx, (index_types, result_type) in enumerate(plot_spec):
        fig, ax = _make_fixed_plot_area_figure(1.5, 1.1,
            include_xlabel=True,
            include_ylabel=(idx == 0),
        )
        ylim_max = 0
        for index_type in index_types:
            avg_values = _convert_mops_to_bops(tputs[index_type][result_type]['avg'], index_type)
            min_values = _convert_mops_to_bops(tputs[index_type][result_type]['min'], index_type)
            max_values = _convert_mops_to_bops(tputs[index_type][result_type]['max'], index_type)
            ydata = avg_values.copy()
            ylim_max = max(ylim_max, max(ydata))
            markevery = range(len(ydata))
            if len(markevery) < len(value_lengths_bytes):
                ydata.append(0)
            xdata = value_lengths_bytes[0:len(ydata)]
            if len(markevery) < len(value_lengths_bytes) and index_type != IndexType.gpu_dycuckoo:
                xdata[-1] = xdata[-2] + 1
            line, = ax.plot(
                xdata, ydata,
                label=INDEX_LABELS[index_type],
                markevery=markevery,
                linewidth=2, markersize=6,
                **INDEX_STYLES[index_type]
            )
            _add_throughput_error_bars(
                ax,
                xdata,
                avg_values,
                min_values,
                max_values,
                color=INDEX_STYLES[index_type]['color']
            )
            if len(markevery) < len(value_lengths_bytes):
                reason = "OOM" if index_type == IndexType.gpu_dycuckoo else "X"
                ax.text(xdata[len(markevery)], ydata[len(markevery)], reason, fontsize=10, color='red', fontweight='bold', ha='center', va='center', zorder=10)
            legend_handles[index_type] = line
        if plot_names[idx].startswith('ht-'):
            cuco_index_type = IndexType.gpu_cuco_static
            cuco_avg_values = _convert_mops_to_bops(
                tputs[cuco_index_type][result_type]['avg'], cuco_index_type
            )
            cuco_min_values = _convert_mops_to_bops(
                tputs[cuco_index_type][result_type]['min'], cuco_index_type
            )
            cuco_max_values = _convert_mops_to_bops(
                tputs[cuco_index_type][result_type]['max'], cuco_index_type
            )
            cuco_xdata = [4, 8, 9]
            inset_ax = ax.inset_axes([0.6, 0.7, 0.35, 0.25])
            cuco_line, = inset_ax.plot(
                cuco_xdata, cuco_avg_values + [0],
                label=INDEX_LABELS[cuco_index_type],
                linewidth=2, markersize=6,
                markevery=range(2),
                **INDEX_STYLES[cuco_index_type]
            )
            _add_throughput_error_bars(
                inset_ax,
                cuco_xdata,
                cuco_avg_values,
                cuco_min_values,
                cuco_max_values,
                color=INDEX_STYLES[cuco_index_type]['color']
            )
            inset_ax.text(
                9, 0, "X",
                fontsize=10, color='red', fontweight='bold',
                ha='center', va='center', zorder=10
            )
            inset_ylim = (1.1 * max(cuco_avg_values) + 1) // 2 * 2
            inset_ax.set_xlim(left=0, right=20)
            inset_ax.set_ylim(bottom=0, top=inset_ylim)
            inset_ax.set_xticks([0, 10, 20])
            inset_ax.set_yticks([0, inset_ylim // 2, inset_ylim])
            inset_ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
            inset_ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.5)
            legend_handles[cuco_index_type] = cuco_line
        ax.set_ylim(bottom=0, top=ylim_max * 1.2)
        ax.set_xlim(left=0)
        ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.5)
        ax.set_xlabel('Value Length (B)')
        if idx == 0:
            ax.set_ylabel(r'Throughput ($10^9$/s)')
        fig.savefig(f'{plot_file_prefix}-{plot_names[idx]}.pdf', bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(1, 1, figsize=(6, 1), constrained_layout=True)
    legend_labels = [INDEX_LABELS[i] for i in legend_indexes]
    legend_handles_list = [legend_handles[i] for i in legend_indexes]
    ax.legend(legend_handles_list, legend_labels, loc='center', ncol=4, handlelength=2.5)
    ax.axis("off")
    plt.savefig(f'{plot_file_prefix}-legend.pdf', bbox_inches='tight')
    plt.close(fig)

def suffix_plots(configs_and_results, plot_file_prefix):
    tputs = {}
    plot_specs = [
        (IndexType.gpu_masstree, ResultType.lookup, EXP_GPU_MASSTREE_OPTS, DEFAULT_MAXKEY_LONG),
        (IndexType.gpu_extendhashtable, ResultType.lookup, EXP_GPU_EXTENDHT_OPTS, 2 * DEFAULT_BATCH_SIZE),
        (IndexType.gpu_extendhashtable, ResultType.insert, EXP_GPU_EXTENDHT_OPTS, 2 * DEFAULT_BATCH_SIZE),
    ]
    plot_names = [
        'mt-lookup', 'et-lookup', 'et-insert'
    ]
    for idx, (index_type, result_type, opt_configs, max_key) in enumerate(plot_specs):
        tputs[idx] = {
            'avg': [], 'min': [], 'max': []
        }
        desired_config = {
            ConfigType.index_type: index_type,
            ConfigType.max_keys: max_key,
            ConfigType.keylen_min: DEFAULT_KEY_LENGTH,
            ConfigType.keylen_max: DEFAULT_KEY_LENGTH,
            ConfigType.valuelen_min: DEFAULT_VALUE_LENGTH,
            ConfigType.valuelen_max: DEFAULT_VALUE_LENGTH,
        }
        if result_type == ResultType.lookup:
            desired_config[ConfigType.num_lookups] = DEFAULT_BATCH_SIZE
        else:
            desired_config[ConfigType.num_insdel] = DEFAULT_BATCH_SIZE
        for opt_config in opt_configs:
            if opt_config is None:
                tputs[idx]['avg'].append(0)
                tputs[idx]['min'].append(None)
                tputs[idx]['max'].append(None)
            else:
                result = filter(configs_and_results, {**desired_config, **opt_config}, result_type)
                processed_result = _compute_avg_min_max_from_raw(result[result_type.name]['raw'])
                for metric_type in ['avg', 'min', 'max']:
                    tputs[idx][metric_type].append(processed_result[metric_type])
    # plot
    mt_xticklabels = ['C', 'R', 'RS']
    et_xticklabels = ['R', 'C', 'CT', 'Ct']
    for idx, (index_type, result_type, opt_configs, _) in enumerate(plot_specs):
        fig, ax = _make_fixed_plot_area_figure(1.3, 1.1,
            include_xlabel=False, include_ylabel=(idx == 0))
        avg_values = _convert_mops_to_bops(tputs[idx]['avg'], index_type)
        min_values = _convert_mops_to_bops(tputs[idx]['min'], index_type)
        max_values = _convert_mops_to_bops(tputs[idx]['max'], index_type)
        ydata = avg_values
        xlabel = mt_xticklabels if index_type == IndexType.gpu_masstree else et_xticklabels
        xdata = range(len(xlabel))
        ax.bar(xdata, ydata,
            fill=False,
            edgecolor=INDEX_STYLES[index_type]['color'],
            hatch=HATCH_STYLES[index_type],
            linewidth=2
        )
        _add_throughput_error_bars(
            ax,
            xdata,
            avg_values,
            min_values,
            max_values,
            color=INDEX_STYLES[index_type]['color'],
            for_barplot=True
        )
        if idx == 0:
            ax.text(xdata[1], 0, "OOM", fontsize=10, color='red', fontweight='bold', ha='center', va='bottom')
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
        ax.set_xticks(xdata)
        ax.set_xticklabels(xlabel)
        ax.grid(True, axis='y', which='major', linestyle='--', linewidth=0.6, alpha=0.5)
        if idx == 0:
            ax.set_ylabel(r'Throughput ($10^9$/s)')
        plt.savefig(f'{plot_file_prefix}-{plot_names[idx]}.pdf', bbox_inches='tight')
        plt.close(fig)

def tile_plots(configs_and_results, plot_file_prefix):
    tputs = {}
    index_types = [IndexType.gpu_masstree, IndexType.gpu_extendhashtable]
    plot_names = ['mt', 'et']
    for index_type in index_types:
        for opt_idx, opt_config in enumerate(EXP_MIX_OPTS):
            tputs[(index_type, opt_idx)] = {
                'avg': [], 'min': [], 'max': []
            }
            for mix_read_ratio in EXP_MIX_READ_RATIOS:
                desired_config = {
                    ConfigType.index_type: index_type,
                    ConfigType.max_keys: DEFAULT_MAXKEY_LONG,
                    ConfigType.keylen_prefix: 0,
                    ConfigType.keylen_min: DEFAULT_KEY_LENGTH,
                    ConfigType.keylen_max: DEFAULT_KEY_LENGTH,
                    ConfigType.valuelen_min: DEFAULT_VALUE_LENGTH,
                    ConfigType.valuelen_max: DEFAULT_VALUE_LENGTH,
                    ConfigType.num_mixed: DEFAULT_BATCH_SIZE,
                    ConfigType.mix_read_ratio: mix_read_ratio,
                }
                result = filter(configs_and_results, {**desired_config, **opt_config}, ResultType.mixed)
                processed_result = _compute_avg_min_max_from_raw(result['mixed']['raw'])
                for metric_type in ['avg', 'min', 'max']:
                    tputs[(index_type, opt_idx)][metric_type].append(processed_result[metric_type])
    # plot
    labels = ['FullWarp', 'HalfWarp', 'HalfWarp+PerOpQ']
    styles = [
        {"color": EXTRA_COLORS[0], "marker": "v", "linestyle": ":"},
        {"color": EXTRA_COLORS[1], "marker": "d", "linestyle": "-"},
        {"color": EXTRA_COLORS[2], "marker": "H", "linestyle": "-"},
    ]
    legend_handles = []
    legend_labels = []
    for idx, index_type in enumerate(index_types):
        fig, ax = _make_fixed_plot_area_figure(2.5, 1.3,
            include_xlabel=True,
            include_ylabel=(idx == 0)
        )
        for opt_idx in range(len(EXP_MIX_OPTS)):
            avg_values = _convert_mops_to_bops(tputs[(index_type, opt_idx)]['avg'], index_type)
            min_values = _convert_mops_to_bops(tputs[(index_type, opt_idx)]['min'], index_type)
            max_values = _convert_mops_to_bops(tputs[(index_type, opt_idx)]['max'], index_type)
            ydata = avg_values
            xdata = EXP_MIX_READ_RATIOS
            line, = ax.plot(
                xdata, ydata,
                label=labels[opt_idx],
                linewidth=2, markersize=6,
                **styles[opt_idx]
            )
            _add_throughput_error_bars(
                ax,
                xdata,
                avg_values,
                min_values,
                max_values,
                color=styles[opt_idx]['color'],
            )
            if labels[opt_idx] not in legend_labels:
                legend_handles.append(line)
                legend_labels.append(labels[opt_idx])
        ax.set_ylim(bottom = 0)
        ax.set_xlim(left=0, right=1)
        _, ymax = ax.get_ylim()
        ytick_candidates = [0.2, 0.4]
        for ytick in ytick_candidates:
            num_ticks = int(ymax // ytick)
            if 2 <= num_ticks and num_ticks <= 3:
                yticks = [ytick * x for x in range(num_ticks + 1)]
                break
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
        ax.set_xlabel('Lookup Ratio')
        if idx == 0:
            ax.set_ylabel(r'Throughput ($10^9$/s)')
        ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.5)
        plt.savefig(f'{plot_file_prefix}-{plot_names[idx]}.pdf', bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(1, 1, figsize=(4, 0.3), constrained_layout=True)
    ax.legend(legend_handles, legend_labels, loc='center', ncol=len(legend_labels))
    ax.axis('off')
    plt.savefig(f'{plot_file_prefix}-legend.pdf', bbox_inches='tight')
    plt.close(fig)

def merge_plots(configs_and_results, plot_file_prefix):
    spaces = {}
    tputs = {}
    index_types = [IndexType.gpu_masstree, IndexType.gpu_extendhashtable]
    plot_names = ['mt', 'et']
    for index_type in index_types:
        for prefix_length, key_length in EXP_MERGE_KEY_LENGTHS:
            for merge_level in [0, EXP_MAX_MERGE_LEVEL[index_type]]:
                desired_config = {
                    ConfigType.index_type: index_type,
                    ConfigType.max_keys: DEFAULT_MAXKEY_LONG,
                    ConfigType.keylen_prefix: prefix_length,
                    ConfigType.keylen_min: key_length,
                    ConfigType.keylen_max: key_length,
                    ConfigType.valuelen_min: 1,
                    ConfigType.valuelen_max: 1,
                    ConfigType.num_space: DEFAULT_BATCH_SIZE,
                    OptionalConfigType.merge_level: merge_level,
                }
                result = filter(configs_and_results, desired_config, ResultType.space)
                spaces[(index_type, prefix_length, key_length, merge_level)] = [float(v) for v in result['space']]
    for index_type in index_types:
        tputs[index_type] = {
            'avg': [], 'min': [], 'max': []
        }
        for merge_level in range(0, EXP_MAX_MERGE_LEVEL[index_type] + 1):
            if index_type == IndexType.gpu_masstree:
                if merge_level == 0:
                    continue # skip non-concurrent case
                if merge_level in EXP_GPU_MASSTREE_MERGE_SKIP_LEVEL:
                    tputs[index_type]['avg'].append(0) # takes too long
                    tputs[index_type]['min'].append(0)
                    tputs[index_type]['max'].append(0)
                    continue
            desired_config = {
                ConfigType.index_type: index_type,
                ConfigType.max_keys: DEFAULT_MAXKEY_LONG,
                ConfigType.keylen_prefix: DEFAULT_KEY_LENGTH - 1,
                ConfigType.keylen_min: DEFAULT_KEY_LENGTH,
                ConfigType.keylen_max: DEFAULT_KEY_LENGTH,
                ConfigType.valuelen_min: DEFAULT_VALUE_LENGTH,
                ConfigType.valuelen_max: DEFAULT_VALUE_LENGTH,
                ConfigType.num_insdel: DEFAULT_BATCH_SIZE,
                OptionalConfigType.merge_level: merge_level,
            }
            result = filter(configs_and_results, desired_config, ResultType.delete)
            processed_result = _compute_avg_min_max_from_raw(result['delete']['raw'])
            tputs[index_type]['avg'].append(processed_result['avg'])
            tputs[index_type]['min'].append(processed_result['min'])
            tputs[index_type]['max'].append(processed_result['max'])
    # space plot
    labels = {
        (0, 0): '4B Key (Naive)',
        (0, 1): '4B Key (Merge)',
        (1, 0): 'Common Prefix 32B Key (Naive)',
        (1, 1): 'Common Prefix 32B Key (Merge)',
        (2, 0): 'Random Prefix 32B Key (Naive)',
        (2, 1): 'Random Prefix 32B Key (Merge)',
    }
    styles = {
        (0, 0): {"color": EXTRA_COLORS[0], "marker": "v", "linestyle": ":"},
        (0, 1): {"color": EXTRA_COLORS[1], "marker": "^", "linestyle": "-"},
        (1, 0): {"color": EXTRA_COLORS[2], "marker": "d", "linestyle": ":"},
        (1, 1): {"color": EXTRA_COLORS[3], "marker": "h", "linestyle": "-"},
        (2, 0): {"color": EXTRA_COLORS[5], "marker": "o", "linestyle": ":"},
        (2, 1): {"color": EXTRA_COLORS[4], "marker": "s", "linestyle": "-"},
    }
    margin = 0.03
    legend_handles = []
    legend_labels = []
    for idx, index_type in enumerate(index_types):
        fig_width = 3.3 if idx == 0 else 2.9
        fig, axes = plt.subplots(1, 3, figsize=(fig_width, 1.7), constrained_layout=True)
        for key_idx, (prefix_length, key_length) in enumerate(EXP_MERGE_KEY_LENGTHS):
            for merge_idx, merge_level in enumerate([0, EXP_MAX_MERGE_LEVEL[index_type]]):
                ydata = spaces[(index_type, prefix_length, key_length, merge_level)]
                ydata = [1 - s / ydata[0] for s in ydata]
                line, = axes[key_idx].plot(
                    EXP_MERGE_ERASE_RATIOS, ydata,
                    label=labels[((key_idx, merge_idx))],
                    linewidth=2, markersize=6,
                    **styles[(key_idx, merge_idx)]
                )
                if labels[(key_idx, merge_idx)] not in legend_labels:
                    legend_labels.append(labels[(key_idx, merge_idx)])
                    legend_handles.append(line)
            axes[key_idx].set_ylim(bottom=-margin, top=1+margin)
            axes[key_idx].set_xlim(left=-margin, right=1+margin)
            axes[key_idx].grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.5)
            axes[key_idx].set_xticks([0, 0.5, 1])
            axes[key_idx].set_xticklabels(['0', '', '1'])
            axes[key_idx].set_yticks([0, 0.5, 1])
            if key_idx != 0:
                axes[key_idx].set_yticklabels([])
        if idx == 0:
            axes[0].set_ylabel('Relative\nMemory Reduction')
        axes[1].set_xlabel('Delete Ratio')
        plt.savefig(f'{plot_file_prefix}-{plot_names[idx]}-space.pdf', bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(1, 1, figsize=(7, 0.5), constrained_layout=True)
    ax.legend(
        legend_handles,
        legend_labels,
        loc='center',
        ncol=3,
    )
    ax.axis('off')
    plt.savefig(f'{plot_file_prefix}-legend.pdf', bbox_inches='tight')
    plt.close(fig)
    #tput plot
    mt_xticklabels = ['Naive', 'Merge\nNodes', '+PPM', '+Root\nCollect']
    et_xticklabels = ['Naive', 'Merge\nChains', '+Merge\nBuckets']
    for idx, index_type in enumerate(index_types):
        fig, ax = _make_fixed_plot_area_figure(0.8 * len(tputs[index_type]['avg']), 1.2,
            include_xlabel=False, include_ylabel=(idx == 0))
        avg_values = _convert_mops_to_bops(tputs[index_type]['avg'], index_type)
        min_values = _convert_mops_to_bops(tputs[index_type]['min'], index_type)
        max_values = _convert_mops_to_bops(tputs[index_type]['max'], index_type)
        ydata = avg_values
        xlabel = mt_xticklabels if index_type == IndexType.gpu_masstree else et_xticklabels
        xdata = range(len(xlabel))
        ax.bar(xdata, ydata,
            fill=False,
            edgecolor=INDEX_STYLES[index_type]['color'],
            hatch=HATCH_STYLES[index_type],
            linewidth=2
        )
        _add_throughput_error_bars(
            ax,
            xdata,
            avg_values,
            min_values,
            max_values,
            color=INDEX_STYLES[index_type]['color'],
            for_barplot=True
        )
        ax.set_ylim(bottom=0)
        ax.set_xticks(xdata)
        ax.set_xticklabels(xlabel)
        ax.grid(True, axis='y', which='major', linestyle='--', linewidth=0.6, alpha=0.5)
        if idx == 0:
            ax.set_ylabel(r'Throughput ($10^9$/s)')
        plt.savefig(f'{plot_file_prefix}-{plot_names[idx]}-tput.pdf', bbox_inches='tight')
        plt.close(fig)


def intro_plots(configs_and_results, plot_file_prefix):
    tputs = {}
    tree_indexes = [IndexType.cpu_art, IndexType.cpu_masstree, IndexType.gpu_masstree,]
    hashtable_indexes = [
        IndexType.cpu_libcuckoo,
        IndexType.cpu_onetbb,
        IndexType.gpu_cuckoohashtable,
        IndexType.gpu_chainhashtable,
        IndexType.gpu_extendhashtable,
    ]
    plot_spec = [
        (0, tree_indexes, [ResultType.lookup, ResultType.scan, ResultType.mixed]),
        (1, hashtable_indexes, [ResultType.lookup, ResultType.mixed]),
    ]
    intro_plot_key_length = 8
    plot_names = ['tree', 'ht']
    for _, index_types, result_types in plot_spec:
        for result_type in result_types:
            for index_type in index_types:
                desired_config = {
                    ConfigType.index_type: index_type,
                    ConfigType.dataset_file: MEME_DATASET_PATH,
                    ConfigType.valuelen_min: DEFAULT_VALUE_LENGTH_OVERVIEW,
                    ConfigType.valuelen_max: DEFAULT_VALUE_LENGTH_OVERVIEW,
                }
                if index_type in INDEX_TYPES_ROBUST + INDEX_TYPES_GPU_BASELINE:
                    desired_config[ConfigType.use_pinned_host_memory] = 0
                if result_type == ResultType.lookup:
                    desired_config[ConfigType.num_lookups] = BATCH_SIZE_MEME
                elif result_type == ResultType.scan:
                    desired_config[ConfigType.num_scans] = BATCH_SIZE_MEME
                    desired_config[ConfigType.scan_count] = DEFAULT_SCAN_COUNT
                else:
                    desired_config[ConfigType.num_mixed] = BATCH_SIZE_MEME
                    desired_config[ConfigType.mix_read_ratio] = DEFAULT_MIX_READ_RATIO
                result = filter(configs_and_results, desired_config, result_type)
                processed_result = _compute_avg_min_max_from_raw(result[result_type.name]['raw'])
                tputs[(index_type, result_type)] = {
                    'avg': [processed_result['avg']],
                    'min': [processed_result['min']],
                    'max': [processed_result['max']],
                }
    # plot
    for idx, index_types, result_types in plot_spec:
        fig, ax = _make_fixed_plot_area_figure(0.9 * len(result_types), 1.2,
            include_xlabel=False, include_ylabel=(idx == 0))
        bar_width = 0.22 if idx == 0 else 0.22 * 3 / len(index_types)
        bar_spacing = bar_width * 1.2
        group_centers = [group_idx for group_idx in range(len(result_types))]
        bar_offsets = [
            (index_idx - (len(index_types) - 1) / 2) * bar_spacing
            for index_idx in range(len(index_types))
        ]
        plot_top = 0
        for group_center, result_type in zip(group_centers, result_types):
            our_ymax = 0
            baseline_ymax = 0
            our_x = []
            for bar_offset, index_type in zip(bar_offsets, index_types):
                avg_values = _convert_mops_to_bops(tputs[(index_type, result_type)]['avg'], index_type)
                min_values = _convert_mops_to_bops(tputs[(index_type, result_type)]['min'], index_type)
                max_values = _convert_mops_to_bops(tputs[(index_type, result_type)]['max'], index_type)
                ydata = avg_values
                plot_top = max(plot_top, max_values[0] if max_values[0] is not None else ydata[0])
                xdata = [group_center + bar_offset]
                if index_type in INDEX_TYPES_ROBUST:
                    our_ymax = max(our_ymax, ydata[0])
                    our_x.append(xdata[0])
                else:
                    baseline_ymax = max(baseline_ymax, ydata[0])
                ax.bar(xdata, ydata,
                    width=bar_width,
                    fill=False,
                    edgecolor=INDEX_STYLES[index_type]['color'],
                    hatch=HATCH_STYLES[index_type],
                    linewidth=(2 if index_type in INDEX_TYPES_ROBUST else 1)
                )
                _add_throughput_error_bars(
                    ax,
                    xdata,
                    avg_values,
                    min_values,
                    max_values,
                    color=INDEX_STYLES[index_type]['color'],
                    for_barplot=True
                )
            ax.text(sum(our_x) / len(our_x), our_ymax, f'{our_ymax / baseline_ymax:.1f}x', fontsize=12, ha='center', va='bottom')
        ax.set_ylim(bottom=0, top=plot_top * 1.2)
        xmargin = bar_spacing * len(index_types)
        ax.set_xlim(group_centers[0] - xmargin, group_centers[-1] + xmargin)
        ax.set_xticks(group_centers)
        ax.set_xticklabels([result_type.name for result_type in result_types])
        ax.grid(True, axis='y', which='major', linestyle='--', linewidth=0.6, alpha=0.5)
        if idx == 0:
            ax.set_ylabel(r'Throughput ($10^9$/s)')
        plt.savefig(f'{plot_file_prefix}-{plot_names[idx]}.pdf', bbox_inches='tight')
        plt.close(fig)

def load_factor_plots(configs_and_results, plot_file_prefix):
    tputs = {}
    index_types = [
        IndexType.gpu_cuckoohashtable,
        IndexType.gpu_chainhashtable,
        IndexType.gpu_extendhashtable,
    ]
    result_types = [ResultType.insert, ResultType.delete, ResultType.lookup]
    for index_type in index_types:
        tputs[index_type] = {}
        for result_type in result_types:
            tputs[index_type][result_type] = {
                'load_factor': [], 'avg': [], 'min': [], 'max': []
            }
        factor_config_type, factors = EXP_HT_LOADFACTORS[index_type]
        desired_config = {
            ConfigType.index_type: index_type,
            ConfigType.max_keys: DEFAULT_MAXKEY_LONG,
            ConfigType.keylen_min: 1,
            ConfigType.keylen_max: 1,
            ConfigType.valuelen_min: 1,
            ConfigType.valuelen_max: 1,
            ConfigType.num_lookups: DEFAULT_BATCH_SIZE,
            ConfigType.num_insdel: DEFAULT_BATCH_SIZE,
            ConfigType.ht_print_load_factor: 1,
        }
        for factor in factors:
            result = filter(configs_and_results, {**desired_config, factor_config_type: factor}, ResultType.lookup)
            load_factor = result['load_factor']
            for result_type in result_types:
                processed_result = _compute_avg_min_max_from_raw(result[result_type.name]['raw'])
                tputs[index_type][result_type]['load_factor'].append(load_factor)
                for metric_type in ['avg', 'min', 'max']:
                    tputs[index_type][result_type][metric_type].append(processed_result[metric_type])
    # plot
    legend_handles = []
    legend_labels = []
    for idx, result_type in enumerate(result_types):
        fig, ax = _make_fixed_plot_area_figure(1.5, 1.1,
            include_xlabel=True,
            include_ylabel=(idx == 0),
        )
        for index_type in index_types:
            xdata = tputs[index_type][result_type]['load_factor']
            avg_values = _convert_mops_to_bops(tputs[index_type][result_type]['avg'], index_type)
            min_values = _convert_mops_to_bops(tputs[index_type][result_type]['min'], index_type)
            max_values = _convert_mops_to_bops(tputs[index_type][result_type]['max'], index_type)
            line, = ax.plot(
                xdata, avg_values,
                label=INDEX_LABELS[index_type],
                linewidth=2, markersize=6,
                **INDEX_STYLES[index_type]
            )
            _add_throughput_error_bars(
                ax,
                xdata,
                avg_values,
                min_values,
                max_values,
                color=INDEX_STYLES[index_type]['color']
            )
            if idx == 0:
                legend_handles.append(line)
                legend_labels.append(INDEX_LABELS[index_type])
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0.6, right=1.0)
        ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
        ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.5)
        ax.set_xlabel('Load Factor')
        if idx == 0:
            ax.set_ylabel(r'Throughput ($10^9$/s)')
        plt.savefig(f'{plot_file_prefix}-{result_type.name}.pdf', bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(1, 1, figsize=(6, 0.3), constrained_layout=True)
    ax.legend(legend_handles, legend_labels, loc='center', ncol=len(legend_labels))
    ax.axis("off")
    plt.savefig(f'{plot_file_prefix}-legend.pdf', bbox_inches='tight')
    plt.close(fig)

def batch_plots(configs_and_results, plot_file_prefix):
    tputs = {}
    latencies = {}
    for index_type in INDEX_TYPES_ROBUST:
        tputs[index_type] = {
            'avg': [], 'min': [], 'max': []
        }
        latencies[index_type] = {
            'avg': [], 'min': [], 'max': []
        }
        for batch_size in EXP_BATCHSIZES:
            desired_config = {
                ConfigType.index_type: index_type,
                ConfigType.max_keys: DEFAULT_MAXKEY_LONG,
                ConfigType.keylen_prefix: 0,
                ConfigType.keylen_min: DEFAULT_KEY_LENGTH,
                ConfigType.keylen_max: DEFAULT_KEY_LENGTH,
                ConfigType.valuelen_min: DEFAULT_VALUE_LENGTH,
                ConfigType.valuelen_max: DEFAULT_VALUE_LENGTH,
                ConfigType.num_mixed: batch_size,
                ConfigType.mix_read_ratio: DEFAULT_MIX_READ_RATIO,
                ConfigType.mix_presort: 1,
                OptionalConfigType.tile_size: 16,
            }
            result = filter(configs_and_results, desired_config, ResultType.mixed)
            processed_result = _compute_avg_min_max_from_raw(result['mixed']['raw'])
            for metric_type in ['avg', 'min', 'max']:
                tputs[index_type][metric_type].append(processed_result[metric_type])
            latencies[index_type]['avg'].append(batch_size / processed_result['avg'] / 1000)
            latencies[index_type]['min'].append(batch_size / processed_result['max'] / 1000)
            latencies[index_type]['max'].append(batch_size / processed_result['min'] / 1000)
    # plot
    plot_spec = [
        ('throughput', tputs, 'Throughput (Mop/s)', False),
        ('latency', latencies, 'Latency (ms)', True),
    ]
    legend_handles = []
    legend_labels = []
    for idx, (plot_name, plot_data, ylabel, log_y) in enumerate(plot_spec):
        fig, ax = _make_fixed_plot_area_figure(2.3, 1.3,
            include_xlabel=True,
            include_ylabel=True,
        )
        for index_type in INDEX_TYPES_ROBUST:
            line, = ax.plot(
                EXP_BATCHSIZES, plot_data[index_type]['avg'],
                label=INDEX_LABELS[index_type],
                linewidth=2, markersize=6,
                **INDEX_STYLES[index_type]
            )
            _add_throughput_error_bars(
                ax,
                EXP_BATCHSIZES,
                plot_data[index_type]['avg'],
                plot_data[index_type]['min'],
                plot_data[index_type]['max'],
                color=INDEX_STYLES[index_type]['color']
            )
            if idx == 0:
                legend_handles.append(line)
                legend_labels.append(INDEX_LABELS[index_type])
        ax.set_xscale('log')
        if log_y:
            ax.set_yscale('log')
        else:
            ax.set_ylim(bottom=0)
        ax.set_xlim(left=EXP_BATCHSIZES[0], right=EXP_BATCHSIZES[-1])
        ax.set_xticks(EXP_BATCHSIZES)
        ax.tick_params(axis='y', which='minor', left=False)
        ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.5)
        ax.set_xlabel('Batch Size')
        ax.set_ylabel(ylabel)
        plt.savefig(f'{plot_file_prefix}-{plot_name}.pdf', bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(1, 1, figsize=(6, 0.3), constrained_layout=True)
    ax.legend(legend_handles, legend_labels, loc='center', ncol=len(legend_labels))
    ax.axis("off")
    plt.savefig(f'{plot_file_prefix}-legend.pdf', bbox_inches='tight')
    plt.close(fig)

def meme_plots(configs_and_results, plot_file_prefix, cpu_input_plot=False):
    tputs = {}
    tree_indexes = [IndexType.cpu_art, IndexType.cpu_masstree, IndexType.gpu_masstree,]
    hashtable_indexes = [IndexType.cpu_libcuckoo, IndexType.cpu_onetbb, IndexType.gpu_cuckoohashtable, IndexType.gpu_chainhashtable, IndexType.gpu_extendhashtable,]
    for index_type in tree_indexes + hashtable_indexes:
        tputs[index_type] = {}
        result_types = [ResultType.lookup, ResultType.insert, ResultType.update, ResultType.delete, ResultType.mixed]
        if index_type in IS_INDEX_TYPE_ORDERED:
            result_types.append(ResultType.scan)
        for result_type in result_types:
            tputs[index_type][result_type] = {
                'avg': [], 'min': [], 'max': []
            }
            desired_config = {
                ConfigType.index_type: index_type,
                ConfigType.dataset_file: MEME_DATASET_PATH,
                ConfigType.valuelen_min: DEFAULT_VALUE_LENGTH_OVERVIEW,
                ConfigType.valuelen_max: DEFAULT_VALUE_LENGTH_OVERVIEW,
            }
            if index_type in INDEX_TYPES_ROBUST + INDEX_TYPES_GPU_BASELINE:
                desired_config[ConfigType.use_pinned_host_memory] = 1 if cpu_input_plot else 0
            if result_type == ResultType.lookup:
                desired_config[ConfigType.num_lookups] = BATCH_SIZE_MEME
            elif result_type in [ResultType.insert, ResultType.delete]:
                desired_config[ConfigType.num_insdel] = BATCH_SIZE_MEME
            elif result_type == ResultType.mixed:
                desired_config[ConfigType.num_mixed] = BATCH_SIZE_MEME
                desired_config[ConfigType.mix_read_ratio] = DEFAULT_MIX_READ_RATIO
            elif result_type == ResultType.scan:
                desired_config[ConfigType.num_scans] = BATCH_SIZE_MEME
                desired_config[ConfigType.scan_count] = DEFAULT_SCAN_COUNT
            elif result_type == ResultType.update:
                    desired_config[ConfigType.num_updates] = BATCH_SIZE_MEME
            if result_type != ResultType.update or index_type in IS_INDEX_TYPE_SUPPORT_UPDATE:
                result = filter(configs_and_results, desired_config, result_type)
                processed_result = _compute_avg_min_max_from_raw(result[result_type.name]['raw'])
                for metric_type in ['avg', 'min', 'max']:
                    tputs[index_type][result_type][metric_type].append(processed_result[metric_type])
            else:
                for metric_type in ['avg', 'min', 'max']:
                    tputs[index_type][result_type][metric_type].append(0.0)
    # plot
    plot_spec = [
        (tree_indexes, [ResultType.lookup, ResultType.scan, ResultType.insert, ResultType.update, ResultType.delete, ResultType.mixed]),
        (hashtable_indexes, [ResultType.lookup, ResultType.insert, ResultType.update, ResultType.delete, ResultType.mixed]),
    ]
    plot_names = ['tree', 'ht']
    legend_handles = []
    legend_labels = []
    for index_type in [IndexType.cpu_art, IndexType.gpu_masstree,
                       IndexType.cpu_masstree, IndexType.gpu_cuckoohashtable,
                       IndexType.cpu_libcuckoo, IndexType.gpu_chainhashtable,
                       IndexType.cpu_onetbb, IndexType.gpu_extendhashtable]:
        index_label = INDEX_LABELS[index_type]
        if index_label in legend_labels:
            continue
        legend_handles.append(mpatch.Patch(
            fill=False,
            edgecolor=INDEX_STYLES[index_type]['color'],
            hatch=HATCH_STYLES[index_type],
            linewidth=(2 if index_type in INDEX_TYPES_ROBUST else 1),
        ))
        legend_labels.append(index_label)
    for idx, (index_types, result_types) in enumerate(plot_spec):
        fig_width = 3.2
        fig, ax = _make_fixed_plot_area_figure(fig_width, 1.5, include_xlabel=False, include_ylabel=(idx == 0))
        bar_width = 0.22 if len(index_types) == 3 else 0.15
        bar_spacing = bar_width * 1.2
        group_centers = [group_idx for group_idx in range(len(result_types))]
        bar_offsets = [
            (index_idx - (len(index_types) - 1) / 2) * bar_spacing
            for index_idx in range(len(index_types))
        ]
        plot_top = 0
        for group_center, result_type in zip(group_centers, result_types):
            our_ymax = 0
            baseline_ymax = 0
            our_x = []
            for bar_offset, index_type in zip(bar_offsets, index_types):
                avg_values = _convert_mops_to_bops(tputs[index_type][result_type]['avg'], index_type)
                min_values = _convert_mops_to_bops(tputs[index_type][result_type]['min'], index_type)
                max_values = _convert_mops_to_bops(tputs[index_type][result_type]['max'], index_type)
                ydata = avg_values
                plot_top = max(plot_top, max_values[0] if max_values[0] is not None else ydata[0])
                xdata = [group_center + bar_offset]
                if index_type in INDEX_TYPES_ROBUST:
                    our_ymax = max(our_ymax, ydata[0])
                    our_x.append(xdata[0])
                else:
                    baseline_ymax = max(baseline_ymax, ydata[0])
                ax.bar(xdata, ydata,
                    width=bar_width,
                    fill=False,
                    edgecolor=INDEX_STYLES[index_type]['color'],
                    hatch=HATCH_STYLES[index_type],
                    linewidth=(2 if index_type in INDEX_TYPES_ROBUST else 1)
                )
                _add_throughput_error_bars(
                    ax,
                    xdata,
                    avg_values,
                    min_values,
                    max_values,
                    color=INDEX_STYLES[index_type]['color'],
                    for_barplot=True
                )
            if baseline_ymax > 0 and our_ymax > 0:
                ax.text(sum(our_x) / len(our_x), our_ymax, f'{our_ymax / baseline_ymax:.1f}x', fontsize=12, ha='center', va='bottom')
        ax.set_ylim(bottom=0, top=plot_top * 1.2)
        xmargin = bar_spacing * len(index_types)
        ax.set_xlim(group_centers[0] - xmargin, group_centers[-1] + xmargin)
        ax.set_xticks(group_centers)
        ax.set_xticklabels([result_type.name for result_type in result_types])
        ax.grid(True, axis='y', which='major', linestyle='--', linewidth=0.6, alpha=0.5)
        if idx == 0:
            ax.set_ylabel(r'Throughput ($10^9$/s)')
        plt.savefig(f'{plot_file_prefix}-{plot_names[idx]}.pdf', bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(1, 1, figsize=(6, 0.5), constrained_layout=True)
    ax.legend(legend_handles, legend_labels, loc='center', ncol=len(legend_labels)/2,
              handlelength=2, handletextpad=0.5)
    ax.axis('off')
    plt.savefig(f'{plot_file_prefix}-legend.pdf', bbox_inches='tight')
    plt.close(fig)

    ycsb_tputs = {}
    ycsb_index_types = INDEX_TYPES_ROBUST + INDEX_TYPES_CPU_BASELINE
    for index_type in ycsb_index_types:
        ycsb_tputs[index_type] = {}
        for read_ratio in EXP_YCSB_READ_RATIOS:
            if index_type not in IS_INDEX_TYPE_SUPPORT_UPDATE and read_ratio < 1:
                continue
            ycsb_tputs[index_type][read_ratio] = {
                'avg': [], 'min': [], 'max': []
            }
            for ycsb_theta in EXP_YCSB_THETAS:
                desired_config = {
                    ConfigType.index_type: index_type,
                    ConfigType.dataset_file: MEME_DATASET_PATH,
                    ConfigType.valuelen_min: DEFAULT_VALUE_LENGTH_OVERVIEW,
                    ConfigType.valuelen_max: DEFAULT_VALUE_LENGTH_OVERVIEW,
                    ConfigType.num_ycsb: BATCH_SIZE_MEME,
                    ConfigType.ycsb_read_ratio: read_ratio,
                    ConfigType.lookup_theta: ycsb_theta,
                    ConfigType.rep_ycsb: NUM_REPEATS,
                }
                if index_type in [IndexType.gpu_masstree, IndexType.gpu_extendhashtable]:
                    desired_config[OptionalConfigType.allocator_pool_ratio] = 0.7
                result = filter(configs_and_results, desired_config, ResultType.ycsb)
                processed_result = _compute_avg_min_max_from_raw(result['ycsb']['raw'])
                for metric_type in ['avg', 'min', 'max']:
                    ycsb_tputs[index_type][read_ratio][metric_type].append(processed_result[metric_type])

    plot_names = ['A', 'B', 'C']
    ycsb_plot_spec = [
        ('tree', [IndexType.cpu_art, IndexType.cpu_masstree, IndexType.gpu_masstree], False),
        ('ht', [IndexType.gpu_chainhashtable, IndexType.gpu_cuckoohashtable, IndexType.gpu_extendhashtable, IndexType.cpu_libcuckoo, IndexType.cpu_onetbb], True),
    ]
    legend_handles = []
    legend_labels = []
    for index_type in [IndexType.cpu_art, IndexType.gpu_masstree,
                       IndexType.cpu_masstree, IndexType.gpu_cuckoohashtable,
                       IndexType.cpu_libcuckoo, IndexType.gpu_chainhashtable,
                       IndexType.cpu_onetbb, IndexType.gpu_extendhashtable]:
        index_label = INDEX_LABELS[index_type]
        if index_label in legend_labels:
            continue
        legend_handles.append(mline.Line2D(
            [], [],
            linewidth=2, markersize=6,
            **INDEX_STYLES[index_type]
        ))
        legend_labels.append(index_label)
    for idx, (read_ratio, plot_name) in enumerate(zip(EXP_YCSB_READ_RATIOS, plot_names)):
        for plot_type, index_types, set_xlabel in ycsb_plot_spec:
            fig, ax = _make_fixed_plot_area_figure(2, 1,
                include_xlabel=set_xlabel,
                include_ylabel=(idx == 0),
            )
            for index_type in index_types:
                if read_ratio < 1 and index_type not in IS_INDEX_TYPE_SUPPORT_UPDATE:
                    continue
                avg_values = _convert_mops_to_bops(ycsb_tputs[index_type][read_ratio]['avg'], index_type)
                min_values = _convert_mops_to_bops(ycsb_tputs[index_type][read_ratio]['min'], index_type)
                max_values = _convert_mops_to_bops(ycsb_tputs[index_type][read_ratio]['max'], index_type)
                ax.plot(
                    EXP_YCSB_THETAS, avg_values,
                    label=INDEX_LABELS[index_type],
                    linewidth=2, markersize=6,
                    **INDEX_STYLES[index_type]
                )
                _add_throughput_error_bars(
                    ax,
                    EXP_YCSB_THETAS,
                    avg_values,
                    min_values,
                    max_values,
                    color=INDEX_STYLES[index_type]['color']
                )
            ax.set_ylim(bottom=0)
            _, ymax = ax.get_ylim()
            ytick_candidates = [0.1, 0.2, 0.5]
            for ytick in ytick_candidates:
                num_ticks = int(ymax // ytick)
                if 1 <= num_ticks and num_ticks <= 3:
                    yticks = [ytick * x for x in range(num_ticks + 1)]
                    break
            ax.set_yticks(yticks)
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
            ax.set_xlim(left=0, right=1.0)
            ax.set_xticks([0, 0.5, 1.0])
            ax.grid(True, which='major', linestyle='--', linewidth=0.6, alpha=0.5)
            if set_xlabel:
                ax.set_xlabel(r'Zipfian $\theta$')
            if idx == 0:
                ax.set_ylabel(r'Throughput ($10^9$/s)')
            plt.savefig(f'{plot_file_prefix}-skew-{plot_name}-{plot_type}.pdf', bbox_inches='tight')
            plt.close(fig)
    fig, ax = plt.subplots(1, 1, figsize=(6, 0.5), constrained_layout=True)
    ax.legend(legend_handles, legend_labels, loc='center', ncol=len(legend_labels)/2,
              handlelength=3, handletextpad=0.5)
    ax.axis('off')
    plt.savefig(f'{plot_file_prefix}-skew-legend.pdf', bbox_inches='tight')
    plt.close(fig)


def generate_plots(args, configs_and_results):
    key_length_plots(configs_and_results, Path(args.result_dir) / 'plot_keylength')
    #key_length_plots(configs_and_results, Path(args.result_dir) / 'plot_keylength_cpu', cpu_input_plot=True)
    average_slowdown_cpu(configs_and_results)
    value_length_plots(configs_and_results, Path(args.result_dir) / 'plot_valuelength')
    suffix_plots(configs_and_results, Path(args.result_dir) / 'plot_suffix')
    tile_plots(configs_and_results, Path(args.result_dir) / 'plot_tile')
    merge_plots(configs_and_results, Path(args.result_dir) / 'plot_merge')
    intro_plots(configs_and_results, Path(args.result_dir) / 'plot_intro')
    load_factor_plots(configs_and_results, Path(args.result_dir) / 'plot_loadfactor')
    batch_plots(configs_and_results, Path(args.result_dir) / 'plot_batch')
    if not args.skip_meme:
        meme_plots(configs_and_results, Path(args.result_dir) / 'plot_meme')
        #meme_plots(configs_and_results, Path(args.result_dir) / 'plot_meme_cpu', cpu_input_plot=True)
    cpu_input_plots(configs_and_results, Path(args.result_dir) / 'plot_cpu_input')

if __name__ == "__main__":
    args = parse_args_for_plot()
    configs_and_results = read_configs_and_results(args)
    generate_plots(args, configs_and_results)
