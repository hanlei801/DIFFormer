import argparse
import sys
sys.path.append('../main')
from parse_plot import parse_suffix, parser_add_main_args

import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import os
import cartopy
import scipy.io as io
import cartopy.io.img_tiles as img_tiles
from matplotlib.font_manager import FontProperties
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.signal import convolve2d
import datetime
font_path = '/data/run01/scv9557/Font/arial.ttf'  # 例如在 Linux 上
font_prop = FontProperties(fname=font_path)

# plt.rcParams['font.sans-serif'] = font_prop.get_name()
# plt.rcParams['axes.unicode_minus'] = False  # 解决负号 '-' 显示为方块的问题


class StormSurgeVisualizer:
    def __init__(self, result_dir, output_dir, data_path, step, pre_step, pred_step, tyid, lon_min, lon_max, lat_min, lat_max, fig_num, name_v, name_a, name_e, hname_va, hname_e):
        self.result_dir = result_dir
        self.output_dir = output_dir
        self.data_path = data_path
        self.step = step
        self.pre_step = pre_step
        self.pred_step = pred_step
        self.tyid = tyid
        self.lon_min = lon_min
        self.lon_max = lon_max
        self.lat_min = lat_min
        self.lat_max = lat_max
        self.fig_num = fig_num
        self.name_v = name_v
        self.name_a = name_a
        self.name_e = name_e
        self.hname_va = hname_va
        self.hname_e = hname_e

    def load_data(self, file_result, file_lonlat):
        
        global lon, lat

        
        Y_pred = io.loadmat(file_result)['y_predictions'].astype("float32")
        Y_test = io.loadmat(file_result)['y_tests'].astype("float32")
        lon = io.loadmat(file_lonlat)['lon'].astype("float32")
        lat = io.loadmat(file_lonlat)['lat'].astype("float32")

        print(Y_pred.shape)
        print(Y_test.shape)
        Y_pred = Y_pred.reshape((-1, 70775, self.pre_step))
        Y_test = Y_test.reshape((-1, 70775, self.pre_step))

        # Y_test = Y_test.reshape((Y_test.shape[0], pre_step, 2, Y_test.shape[2], Y_test.shape[3]))
        # Y_test = Y_test.transpose(0, 1, 3, 4, 2)

        # Y_pred = Y_pred[:,:,:,:,0] - Y_pred[:,:,:,:,1]
        # Y_test = Y_test[:,:,:,:,0] - Y_test[:,:,:,:,1]

        return lon, lat, Y_pred, Y_test

    def create_fig(self):
        
        fig = plt.figure(figsize=(12, 4))
        rcParams = {
            "font.family": 'DejaVu Sans',
            "font.size": 12,
            "mathtext.default": 'regular',
            "font.serif": ['SimSun'],
            'axes.unicode_minus': False,
            'text.usetex': False
        }
        
        plt.rcParams.update(rcParams)
        
        return fig

    def save_fig(self, fig, fig_name, fig_out):
        os.makedirs(fig_out, exist_ok=True)
        plt.savefig(os.path.join(fig_out, fig_name + '.png'), dpi=300)
        plt.close(fig)
        print(f'{fig_name} complete!')

    def process_storm(self, tyid_index):

        filename = f'{args.method}-{suffix}-{self.tyid[tyid_index]}.mat'

        file_result = os.path.join(self.result_dir, filename)
        
        file_lonlat = os.path.join(self.data_path, f'lonlat.mat')
        lon, lat, Y_pred, Y_test = self.load_data(file_result, file_lonlat)
        # Y_test = data['Y_test']
        # Y_pred = data['Y_pred']
        # kernel = np.ones((3, 3)) / 9.0
        time = times[tyid_index]  # 假设 id 是一个已定义的索引
        date_obj = datetime.datetime.strptime(time, '%Y%m%d')
        # 将 datetime 对象转换为自 Unix 纪元以来的小时数
        dHnum0 = (date_obj.toordinal() - 1 ) * 24

        fig_out = os.path.join(self.output_dir, f'{self.step}_{self.pre_step}', self.tyid[tyid_index])
        for i in range(Y_test.shape[0]):

            # 将天数转换为小时，并加上 5 + i 小时
            dHnum = dHnum0 + step - 1 + i
            new_date_obj = datetime.datetime(1, 1, 1) + datetime.timedelta(hours=dHnum)

            # 将 datetime 对象格式化为字符串
            datestr = new_date_obj.strftime('%Y%m%dT%H')

            fig_name = f'{self.tyid[tyid_index]} {datestr}'
            fig = self.create_fig()
            for j in range(len(self.pred_step) * 3):
                if j < len(self.pred_step):
                    
                    zeta = Y_pred[i, :, :]
                    
                    name = f'${self.pred_step[0]} \enspace hour \enspace {self.name_v}$'
                elif j < len(self.pred_step) * 2:

                    zeta = Y_test[i, :, :]
                    name = f'${self.pred_step[0]} \enspace hour \enspace {self.name_a}$'
                else:

                    zeta1 = Y_pred[i, :, :]
                    zeta2 = Y_test[i, :, :]

                    zeta = zeta1 - zeta2
                    name = f'${self.pred_step[0]} \enspace hour \enspace {self.name_e}$'
                
                # zeta = np.nan_to_num(zeta, nan=np.nanmean(zeta))

                
                projection = ccrs.PlateCarree()

                fig.suptitle(f'{fig_name}', fontsize=16)

                ax = fig.add_subplot(len(self.pred_step), 3,  j + 1, projection=projection)
                
                ax.set_extent([self.lon_min, self.lon_max, self.lat_min, self.lat_max], crs=projection)
                title = name
                scale = '10m'
                land = cfeature.NaturalEarthFeature('physical', 'land', scale, edgecolor='face',
                                            facecolor=cfeature.COLORS['land'])
                ax.add_feature(land, facecolor='0.75')
                ax.coastlines(scale)
                img = ax.scatter(lon, lat, c=zeta, s=1, cmap='jet', vmin=-1, vmax=1, transform=projection)
                # img = ax.pcolormesh(lon, lat, zeta, transform=projection, cmap='jet', 
                #         vmin=-0.2, vmax=0.2, shading='nearest')
                # img = ax.contourf(lon, lat, zeta, transform=projection, cmap='jet',
                #     vmin=-0.2, vmax=0.2, levels=20)
                # img = ax.imshow(zeta, transform=projection, cmap='bwr', 
                # vmin=-0.2, vmax=0.2, extent=[114, 128, 17, 30])        
                ax.set_title(title, fontproperties=font_prop, fontsize=12)
                # cbar = fig.colorbar(img, ax=ax, fraction=0.025, pad=0.04, shrink=0.5)
                
                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.05, 
                            axes_class=plt.Axes, 
                            
                            )
                cb = fig.colorbar(img, cax=cax)
                cb.ax.tick_params(labelsize=10) #设置colorbar刻度字体大小。
                # u_ticks = [-0.2, -0.1, 0, 0.1, 0.2]
                u_ticks = [-1, -0.5, 0, 0.5, 1]
                cb.set_ticks(u_ticks)
                u_ticklabels = [f'${u_tick}$' for u_tick in u_ticks]
                cb.ax.yaxis.set_ticklabels(u_ticklabels,
                fontsize=8,
                                #    ha='center', va='center_baseline'
                                )
                # cbar.clim([-1, 1])
                # ax.set_title(f'{fig_name} - {name}')
                ax.text(0.01, 0.9, f'({fig_num[j]})', transform=ax.transAxes,
                 color='black', fontsize=12)

            self.save_fig(fig, fig_name, fig_out)


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Training Pipeline for Spatial Temporal Prediction')
    parser_add_main_args(parser)
    # args = parser.parse_args()
    args = parser.parse_known_args()[0]

    suffix = parse_suffix(args)

    print(args.method)
    print(suffix)

    
    # 使用示例
    result_dir = f'../predictions/adcirc_ssh'
    output_dir = f'../figures/result/{args.method}'
    data_path = '../../ADCIRC_SSH'

    step = 12
    pre_step = 1
    pred_step = [1]
    train_size = 15
    # 定义日期
    times = ['20180710', '20200811', '20210804', '20230722', '20230901']

    tyid = np.loadtxt(data_path + "/tyid_new.txt")
    tyid_str = []
    for row in tyid:
        # 将每个元素转换为整数后转换为字符串，并用0填充到指定长度
        row_str = str(int(row)).rjust(4, '0')
        tyid_str.append(row_str)

    tyid = tyid_str[train_size:train_size+1]
    # tyid = ['1111', '1205', '1209', '1211', '1214', '1307', '1308', '1312', '1319', '1323', '1407', '1410', '1416', '1509', '1513', '1515', '1521', '1601', '1614', '1616', '1617']
    lon_min = 110
    lon_max = 127
    lat_min = 16
    lat_max = 33
    fig_num = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r']
    name_v = 'DIFFormer'
    name_a = 'SCHISM'
    name_e = 'Bais'
    hname_va = 'SSH (m)'
    hname_e = 'SSH Bais(m)'

    visualizer = StormSurgeVisualizer(result_dir, output_dir, data_path, step, pre_step, pred_step, 
                                      tyid, lon_min, lon_max, lat_min, lat_max, 
                                      fig_num, name_v, name_a, name_e, hname_va, hname_e)
    for tyid_index in range(len(tyid)):
        visualizer.process_storm(tyid_index)