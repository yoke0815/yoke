import tushare as ts
import pandas as pd
from datetime import datetime, timedelta

# 设置你的Tushare Token
TUSHARE_TOKEN = '92f7d88d10fb2e8a1d47f7ce32ea98a9793f863ac00ec2b7fbad78a6'
ts.set_token(TUSHARE_TOKEN)
pro = ts.pro_api()

class TushareDataFetcher:
    """Tushare数据获取器"""

    def __init__(self, token=None):
        if token:
            ts.set_token(token)
            self.pro = ts.pro_api()
        else:
            self.pro = pro

    def get_stock_data(self, ts_code, start_date=None, end_date=None):
        """获取股票日线数据"""
        if end_date is None:
            end_date = datetime.now().strftime('%Y%m%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=1000)).strftime('%Y%m%d')

        print(f"获取 {ts_code} 数据: {start_date} 到 {end_date}")

        try:
            df = self.pro.daily(ts_code=ts_code, start_date=start_date, end_date=end_date)

            if df.empty:
                df = ts.pro_bar(ts_code=ts_code, start_date=start_date, end_date=end_date)

            if df.empty:
                raise ValueError(f"无法获取 {ts_code} 的数据")

            # 重命名列
            column_mapping = {
                'trade_date': 'date', 'open': 'open', 'high': 'high',
                'low': 'low', 'close': 'close', 'vol': 'vol'
            }

            df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})

            # # 确保有volume列
            # if 'volume' not in df.columns and 'amount' in df.columns and 'close' in df.columns:
            #     df['volume'] = df['amount'] / df['close']

            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
                df = df.sort_values('date')

            df = df.reset_index(drop=True)
            df = df[['open', 'high', 'low', 'close', 'vol']]
            csv_path = f"stock_data_{ts_code.replace('.', '_')}.csv"
            df.to_csv(csv_path)
            print(f"成功获取 {len(df)} 条数据")


            return df

        except Exception as e:
            print(f"获取数据失败: {e}")
            raise

    def update_stock_data(self, ts_code, csv_path):
        """更新股票数据"""
        try:
            existing_df = pd.read_csv(csv_path)
            if 'date' in existing_df.columns:
                existing_df['date'] = pd.to_datetime(existing_df['date'])

            last_date = existing_df['date'].max()
            start_date = (last_date + timedelta(days=1)).strftime('%Y%m%d')
            end_date = datetime.now().strftime('%Y%m%d')

            print(f"更新从 {start_date} 开始")
            new_df = self.get_stock_data(ts_code, start_date, end_date)

            if new_df.empty:
                print("无新数据")
                return existing_df

            combined_df = pd.concat([existing_df, new_df], ignore_index=True)
            combined_df = combined_df.drop_duplicates(subset=['date']).sort_values('date')
            combined_df.to_csv(csv_path, index=False)
            print(f"数据已更新，总记录数: {len(combined_df)}")
            return combined_df

        except FileNotFoundError:
            print("首次下载数据")
            return self.get_stock_data(ts_code)

    def get_realtime_quote(self, ts_code):
        """获取实时行情"""
        try:
            df = ts.get_realtime_quotes(ts_code.replace('.SZ', '').replace('.SH', ''))
            if df is not None and not df.empty:
                return {
                    'code': ts_code,
                    'name': df['name'].iloc[0],
                    'price': float(df['price'].iloc[0]),
                    'open': float(df['open'].iloc[0]),
                    'high': float(df['high'].iloc[0]),
                    'low': float(df['low'].iloc[0]),
                    'vol': float(df['vol'].iloc[0]),
                    'time': df['time'].iloc[0]
                }
        except Exception as e:
            print(f"获取实时行情失败: {e}")
        return None
