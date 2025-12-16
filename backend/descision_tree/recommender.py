

import os
import pandas as pd
import numpy as np
import itertools
from collections import Counter, defaultdict
import joblib

from .config import MODEL_PATH, CATEGORICAL_COLS, NUMERIC_COLS
from .data import prepare_X_y  # we reuse the column handling from data.py


class DecisionTreeCollegeRecommender:
    """
    Decision-Tree-based recommendation engine.

    - Uses the SAME data prep and quality logic as CollegeRecommender
      (rank CSVs + college + placement + reviews).
    - Instead of heuristically averaging recent years, predicts
      Closing Rank using a trained DecisionTreeRegressor.
    - DOES NOT use Apriori association-rule boosting. This lets you
      directly compare:

        Apriori+rules:  CollegeRecommender
        Decision Tree : DecisionTreeCollegeRecommender

    - Public method: recommend(user_rank, user_program, ...)
      with the same arguments as your original recommender.
    """

    def __init__(self, data_root_dir="."):
        self.data_root_dir = os.path.abspath(data_root_dir)
        self.dataframes = {}

        # Load raw CSV data (same pattern as original)
        self._load_all_data()
        self._prepare_master_rank_df()
        self._prepare_quality_data()

        # Load trained Decision Tree model
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(f"Decision Tree model not found at {MODEL_PATH}")
        self.model = joblib.load(MODEL_PATH)

        if getattr(self, 'merged_df', pd.DataFrame()).empty:
            print("⚠️ WARNING: Master rank data is empty. Recommendations will fail.")

    # ---------------------
    # IO & loading helpers
    # ---------------------
    def _get_file_path(self, file_name):
        # Same as original: project-root/csv/<file>
        return os.path.join(self.data_root_dir, 'csv', file_name)

    def _load_all_data(self):
        file_names = [
            'college.csv', 'rank_2021.csv', 'rank_2022.csv', 'rank_2023.csv',
            'rank_2024.csv', 'rank_2025.csv', 'placement.csv', 'reviews.csv'
        ]
        for file_name in file_names:
            try:
                df_name = file_name.replace('.csv', '')
                file_path = self._get_file_path(file_name)
                self.dataframes[df_name] = pd.read_csv(file_path, dtype='object')
            except FileNotFoundError:
                print(f"Warning: File {file_name} not found and skipped.")
                continue
            except Exception as e:
                print(f"Error loading {file_name}: {e}")

    # -------------------------
    # Rank / master data prep
    # -------------------------
    def _prepare_master_rank_df(self):
        combined_rank_data = []
        REQUIRED_COLUMNS = ['Year', 'Round', 'Institute', 'Program', 'Stream',
                            'Seat Type', 'Quota', 'Category',
                            'Opening Rank', 'Closing Rank']

        for df_name, df in self.dataframes.items():
            if df_name.startswith('rank_20'):
                df = df.copy()
                try:
                    year = int(df_name.split('_')[1])
                except Exception:
                    year = pd.NA
                df['Year'] = year

                if 'Seat Type' not in df.columns:
                    df['Seat Type'] = 'N/A'

                if 'Stream' in df.columns and not df['Stream'].empty:
                    df['Stream'] = df['Stream'].fillna('').astype(str).str.replace(
                        r'B\.E/B\.Tech.*|B\.E/B\.Arch.*|B\.Tech.*',
                        'b.e/b. tech',
                        regex=True
                    )

                for col in REQUIRED_COLUMNS:
                    if col not in df.columns:
                        df[col] = pd.NA

                combined_rank_data.append(df[REQUIRED_COLUMNS])

        if combined_rank_data:
            master_df = pd.concat(combined_rank_data, ignore_index=True)
            for col in ['Opening Rank', 'Closing Rank']:
                master_df[col] = pd.to_numeric(master_df[col], errors='coerce')

            # Standardize key text columns for reliable filtering
            text_cols_to_clean = ['Institute', 'Program', 'Stream',
                                  'Quota', 'Category', 'Seat Type']
            for col in text_cols_to_clean:
                if col in master_df.columns:
                    master_df[col] = (
                        master_df[col]
                        .astype(str)
                        .str.strip()
                        .str.lower()
                        .replace('nan', '')
                        .fillna('')
                    )
                else:
                    master_df[col] = ''
        else:
            self.merged_df = pd.DataFrame(columns=REQUIRED_COLUMNS + ['District'])
            self.master_rank_df = pd.DataFrame()
            return

        # Merge district info from college.csv if available
        if 'college' in self.dataframes:
            college_df_for_merge = self.dataframes['college'][['Institute', 'District']].copy()
            college_df_for_merge['Institute'] = (
                college_df_for_merge['Institute']
                .astype(str).str.strip().str.lower().replace('nan', '').fillna('')
            )
            college_df_for_merge['District'] = (
                college_df_for_merge['District']
                .astype(str).str.strip().str.lower().replace('nan', '').fillna('')
            )
            self.merged_df = pd.merge(master_df, college_df_for_merge,
                                      on='Institute', how='left')
            if 'District' in self.merged_df.columns:
                self.merged_df['District'] = (
                    self.merged_df['District']
                    .astype(str).str.strip().str.lower().replace('nan', '').fillna('')
                )
        else:
            self.merged_df = master_df
            if 'District' not in self.merged_df.columns:
                self.merged_df['District'] = pd.NA

        self.master_rank_df = master_df

    # -------------------------
    # Quality (placement/review)
    # -------------------------
    def _prepare_quality_data(self):
        # College details
        self.full_college_df = (
            self.dataframes.get('college', pd.DataFrame())
            .copy()
            .rename(columns={'logo_image_url': 'logo_image'})
        )
        if not self.full_college_df.empty:
            cols = ['Institute', 'District', 'Location', 'Website',
                    'logo_image', 'Picture']
            for c in cols:
                if c not in self.full_college_df.columns:
                    self.full_college_df[c] = ''
            self.full_college_df = self.full_college_df.reindex(columns=cols)
        if 'Institute' in self.full_college_df.columns:
            self.full_college_df['Institute'] = (
                self.full_college_df['Institute']
                .astype(str).str.strip().str.lower().replace('nan', '').fillna('')
            )
        if 'District' in self.full_college_df.columns:
            self.full_college_df['District'] = (
                self.full_college_df['District']
                .astype(str).str.strip().str.lower().replace('nan', '').fillna('')
            )

        # Placement data
        placement_df = self.dataframes.get('placement', pd.DataFrame()).copy()
        self.full_placement_df = pd.DataFrame()
        self.placement_max_ctc = pd.DataFrame()
        if not placement_df.empty:
            if 'Institute' in placement_df.columns:
                placement_df['Institute'] = (
                    placement_df['Institute']
                    .astype(str).str.strip().str.lower().replace('nan', '').fillna('')
                )
            if 'Program' in placement_df.columns:
                placement_df['Program'] = (
                    placement_df['Program']
                    .astype(str).str.strip().str.lower().replace('nan', '').fillna('')
                )
            placement_df = placement_df.rename(
                columns={
                    'top_recruiters': 'top recruiter',
                    'job_titles': 'job_title',
                    'inst_rank': 'institute_rank',
                }
            )
            ctc_cols = ['average_ctc', 'median_ctc', 'highest_ctc']
            for col in ctc_cols:
                if col in placement_df.columns:
                    placement_df[col] = pd.to_numeric(placement_df[col], errors='coerce')
            if 'average_ctc' in placement_df.columns:
                try:
                    self.placement_max_ctc = (
                        placement_df.groupby(['Institute', 'Program'])['average_ctc']
                        .max()
                        .reset_index()
                        .rename(columns={'average_ctc': 'Max Average CTC'})
                    )
                except Exception:
                    self.placement_max_ctc = pd.DataFrame()
            try:
                agg_funcs = {}
                for col in ['average_ctc', 'median_ctc', 'highest_ctc']:
                    if col in placement_df.columns:
                        agg_funcs[col] = 'max'
                for col in ['top recruiter', 'job_title', 'institute_rank']:
                    if col in placement_df.columns:
                        agg_funcs[col] = 'first'
                grp_cols = [c for c in ['Institute', 'Program'] if c in placement_df.columns]
                if agg_funcs and grp_cols:
                    self.full_placement_df = (
                        placement_df.groupby(grp_cols)
                        .agg(agg_funcs)
                        .reset_index()
                    )
            except Exception:
                self.full_placement_df = pd.DataFrame()

        # Reviews data
        reviews_df = self.dataframes.get('reviews', pd.DataFrame()).copy()
        self.full_reviews_df = pd.DataFrame()
        self.reviews_avg_for_filter = pd.DataFrame()
        if not reviews_df.empty:
            reviews_df = reviews_df.rename(columns={'college_name': 'Institute'})
            if 'Institute' in reviews_df.columns:
                reviews_df['Institute'] = (
                    reviews_df['Institute']
                    .astype(str).str.strip().str.lower().replace('nan', '').fillna('')
                )
            review_cols = [
                'rating', 'sentiment_score', 'mess_score', 'professor_score',
                'campus_score', 'placements_score', 'infrastructure_score',
                'overall_aspect_score'
            ]
            for col in review_cols:
                if col in reviews_df.columns:
                    reviews_df[col] = pd.to_numeric(reviews_df[col], errors='coerce')
            present_review_cols = [c for c in review_cols if c in reviews_df.columns]
            if present_review_cols:
                self.full_reviews_df = (
                    reviews_df.groupby('Institute')
                    .agg({c: 'mean' for c in present_review_cols})
                    .reset_index()
                )
                if 'placements_score' in self.full_reviews_df.columns:
                    self.full_reviews_df = self.full_reviews_df.rename(
                        columns={'placements_score': 'placement_score'}
                    )
                review_filter_cols = [
                    c for c in [
                        'mess_score', 'professor_score', 'campus_score',
                        'placements_score', 'infrastructure_score',
                        'overall_aspect_score'
                    ] if c in reviews_df.columns
                ]
                if review_filter_cols:
                    tmp = (
                        reviews_df[['Institute'] + review_filter_cols]
                        .groupby('Institute')[review_filter_cols]
                        .mean()
                        .reset_index()
                    )
                    tmp = tmp.rename(
                        columns={
                            'placements_score': 'placements_score_filter',
                            'overall_aspect_score': 'overall_aspect_score_filter'
                        }
                    )
                    self.reviews_avg_for_filter = tmp

        # Combine quality metrics for filtering (same structure)
        try:
            if not self.placement_max_ctc.empty and not self.reviews_avg_for_filter.empty:
                self.combined_quality_df = pd.merge(
                    self.placement_max_ctc,
                    self.reviews_avg_for_filter,
                    on='Institute',
                    how='left'
                )
            elif not self.placement_max_ctc.empty:
                self.combined_quality_df = self.placement_max_ctc.copy()
            elif not self.reviews_avg_for_filter.empty:
                self.combined_quality_df = self.reviews_avg_for_filter.copy()
            else:
                self.combined_quality_df = pd.DataFrame()
        except Exception:
            self.combined_quality_df = pd.DataFrame()

    # -------------------------
    # Metadata getters
    # -------------------------
    def get_unique_programs(self):
        return (
            sorted(self.master_rank_df['Program'].dropna().unique().tolist())
            if not self.master_rank_df.empty else []
        )

    def get_unique_streams(self):
        return (
            sorted(self.master_rank_df['Stream'].dropna().unique().tolist())
            if not self.master_rank_df.empty else []
        )

    def get_unique_quotas(self):
        return (
            sorted(self.master_rank_df['Quota'].dropna().unique().tolist())
            if not self.master_rank_df.empty else []
        )

    def get_unique_categories(self):
        return (
            sorted(self.master_rank_df['Category'].dropna().unique().tolist())
            if not self.master_rank_df.empty else []
        )

    def get_unique_locations(self):
        return (
            sorted(self.merged_df['District'].dropna().unique().tolist())
            if not self.merged_df.empty else []
        )

    # -------------------------
    # Lenient matching helpers
    # -------------------------
    def _clean_user_input(self, s):
        return s.strip().lower() if isinstance(s, str) else ''

    # -------------------------
    # Core prediction logic (Decision Tree)
    # -------------------------
    def _predict_top_colleges_rank_only(
        self,
        program,
        stream='',
        quota='',
        category='',
        district='',
        target_year=2026
    ):
        """
        SAME filter pipeline as original, but:

        - Instead of heuristic averaging of last 1–2 years,
          uses the trained Decision Tree to predict closing rank
          for each candidate (Institute, Program, Stream, Quota, Category).
        """
        df = self.merged_df.copy()

        program = self._clean_user_input(program)
        stream = self._clean_user_input(stream)
        quota = self._clean_user_input(quota)
        category = self._clean_user_input(category)
        district = self._clean_user_input(district)

        for col in ['Program', 'Stream', 'Quota', 'Category', 'District', 'Institute']:
            if col in df.columns:
                df[col] = (
                    df[col].astype(str).str.strip().str.lower().replace('nan', '').fillna('')
                )
            else:
                df[col] = ''

        if program and 'tfw' in program and not category:
            category = 'tuition fee waiver'

        def apply_filters(df_in, prog, strm, qta, cat, dist):
            tmp = df_in.copy()
            if prog:
                exact = tmp[tmp['Program'] == prog].copy()
                if not exact.empty:
                    tmp = exact
                else:
                    contains = tmp[tmp['Program'].str.contains(prog, na=False)].copy()
                    tmp = contains
            if strm:
                t = tmp[tmp['Stream'] == strm].copy()
                if t.empty:
                    t = tmp[tmp['Stream'].str.contains(strm, na=False)].copy()
                if not t.empty:
                    tmp = t
            if qta:
                t = tmp[tmp['Quota'] == qta].copy()
                if t.empty:
                    t = tmp[tmp['Quota'].str.contains(qta, na=False)].copy()
                if not t.empty:
                    tmp = t
            if dist:
                t = tmp[tmp['District'].fillna('') == dist].copy()
                if t.empty:
                    t = tmp[tmp['District'].str.contains(dist, na=False)].copy()
                if not t.empty:
                    tmp = t
            if cat:
                t = tmp[tmp['Category'] == cat].copy()
                if t.empty:
                    t = tmp[tmp['Category'].str.contains(cat, na=False)].copy()
                if not t.empty:
                    tmp = t
            return tmp

        filtered_df = apply_filters(df, program, stream, quota, category, district)
        if filtered_df.empty:
            filtered_df = apply_filters(df, program, stream, quota, '', district)
        if filtered_df.empty:
            filtered_df = apply_filters(df, program, stream, '', '', district)
        if filtered_df.empty:
            filtered_df = apply_filters(df, program, stream, '', '', '')
        if filtered_df.empty:
            filtered_df = apply_filters(df, program, '', '', '', '')
        if filtered_df.empty and program:
            filtered_df = df[df['Program'].str.contains(program, na=False)].copy()

        if filtered_df.empty:
            return pd.DataFrame()

        # Take the latest round for each (Year, Institute, Stream, Quota, Category)
        final_ranks = (
            filtered_df.sort_values('Round', ascending=False)
            .drop_duplicates(
                subset=['Year', 'Institute', 'Stream', 'Quota', 'Category'],
                keep='first'
            )
        )

        if final_ranks.empty:
            return pd.DataFrame()

        # Build one candidate row per (Institute, Program, Stream, Quota, Category)
        grouping_cols = ['Institute', 'Program', 'Stream', 'Quota', 'Category']
        candidates = (
            final_ranks.sort_values('Year', ascending=False)
            .drop_duplicates(subset=grouping_cols, keep='first')
            .copy()
        )

        if candidates.empty:
            return pd.DataFrame()

        # Attach placement & review features needed by the Decision Tree
        # Using the same aggregated tables created in _prepare_quality_data
        if not self.full_placement_df.empty:
            merge_on = ['Institute', 'Program'] if 'Program' in self.full_placement_df.columns else ['Institute']
            candidates = candidates.merge(self.full_placement_df, on=merge_on, how='left')

        if not self.full_reviews_df.empty:
            candidates = candidates.merge(self.full_reviews_df, on='Institute', how='left')

        # Prepare feature matrix X with CATEGORICAL_COLS + NUMERIC_COLS
        # (prepare_X_y will also fill missing cols but we ignore y)
        X_cand, _ = prepare_X_y(candidates)

        # Predict closing rank for each candidate
        y_pred = self.model.predict(X_cand)
        candidates['Predicted Closing Rank'] = y_pred

        # Return a DataFrame in the same basic shape as original:
        cols_out = [
            'Institute', 'Program', 'Stream', 'Seat Type',
            'Quota', 'Category', 'Opening Rank', 'Predicted Closing Rank'
        ]
        for c in cols_out:
            if c not in candidates.columns:
                candidates[c] = np.nan

        result = candidates[cols_out].copy()
        return result

    # -------------------------
    # Scoring / ordering helpers
    # -------------------------
    def _filter_top_colleges_by_metrics(self, df, min_ctc, min_placements_score=0):
        filtered_df = df.copy()
        if min_ctc > 0 and 'Max Average CTC' in filtered_df.columns:
            filtered_df = filtered_df[filtered_df['Max Average CTC'] >= min_ctc]
        if min_placements_score > 0 and 'placements_score_filter' in filtered_df.columns:
            filtered_df = filtered_df[filtered_df['placements_score_filter'] >= min_placements_score]

        if filtered_df.empty:
            return pd.DataFrame()

        sort_cols = []
        if 'Max Average CTC' in filtered_df.columns:
            sort_cols.append('Max Average CTC')
        if 'overall_aspect_score_filter' in filtered_df.columns:
            sort_cols.append('overall_aspect_score_filter')
        sort_cols.append('Predicted Closing Rank')

        ascending = [
            False if c in ['Max Average CTC', 'overall_aspect_score_filter'] else True
            for c in sort_cols
        ]

        final_display = (
            filtered_df.sort_values(by=sort_cols, ascending=ascending)
            .drop_duplicates(
                subset=['Institute', 'Program', 'Stream', 'Quota', 'Category'],
                keep='first'
            )
            .head(10)
        )

        return final_display

    def _finalize_table(self, ranked_filtered_df):
        final_df = ranked_filtered_df[
            ['Institute', 'Program', 'Stream', 'Seat Type',
             'Quota', 'Category', 'Opening Rank', 'Predicted Closing Rank']
        ].copy()

        # Merge college info
        if not getattr(self, 'full_college_df', pd.DataFrame()).empty:
            final_df = pd.merge(final_df, self.full_college_df, on='Institute', how='left')
        else:
            final_df['District'] = ''
            final_df['Location'] = ''
            final_df['Website'] = ''
            final_df['logo_image'] = ''
            final_df['Picture'] = ''

        # Merge placement info
        if not getattr(self, 'full_placement_df', pd.DataFrame()).empty:
            merge_on = ['Institute', 'Program'] if 'Program' in self.full_placement_df.columns else ['Institute']
            final_df = pd.merge(final_df, self.full_placement_df, on=merge_on, how='left')

        # Merge review info
        if not getattr(self, 'full_reviews_df', pd.DataFrame()).empty:
            final_df = pd.merge(final_df, self.full_reviews_df, on='Institute', how='left')

        all_cols_to_select = [
            'Institute', 'Program', 'Stream', 'Seat Type', 'Quota', 'Category',
            'Opening Rank', 'Predicted Closing Rank',
            'District', 'Location', 'Website', 'logo_image', 'Picture',
            'average_ctc', 'median_ctc', 'highest_ctc', 'top recruiter',
            'job_title', 'institute_rank',
            'rating', 'sentiment_score', 'mess_score', 'professor_score',
            'campus_score', 'placement_score',
            'infrastructure_score', 'overall_aspect_score'
        ]

        for c in all_cols_to_select:
            if c not in final_df.columns:
                final_df[c] = ''

        final_df = final_df.reindex(columns=all_cols_to_select)
        final_df = final_df.rename(columns={'Predicted Closing Rank': 'Closing Rank'})

        numeric_cols = [
            'Opening Rank', 'Closing Rank', 'average_ctc', 'median_ctc', 'highest_ctc',
            'institute_rank', 'rating', 'sentiment_score', 'mess_score',
            'professor_score', 'campus_score', 'placement_score',
            'infrastructure_score', 'overall_aspect_score'
        ]

        for col in numeric_cols:
            if col in final_df.columns:
                final_df[col] = pd.to_numeric(final_df[col], errors='coerce').fillna(0)

        for col in final_df.columns:
            if col not in numeric_cols:
                final_df[col] = final_df[col].fillna('')

        return final_df.head(10)

    # -------------------------
    # Public recommend method
    # -------------------------
    def recommend(
        self,
        user_rank,
        user_program,
        user_stream='',
        user_quota='',
        user_category='',
        user_location='',
        min_ctc=0,
        min_placements_score=0,
        target_year=2026
    ):
        """
        SAME interface and flow as original CollegeRecommender.recommend,
        but with Decision Tree predictions and NO Apriori rule boosting.
        """

        ranked_predictions_df = self._predict_top_colleges_rank_only(
            program=user_program,
            stream=user_stream,
            quota=user_quota,
            category=user_category,
            district=user_location,
            target_year=target_year,
        )

        if ranked_predictions_df.empty:
            return {
                'status': 'error',
                'message': "No historical data found for the specified filters."
            }

        try:
            user_rank_val = float(user_rank)
        except Exception:
            return {'status': 'error', 'message': 'Invalid value for user_rank.'}

        ranked_results_df = (
            ranked_predictions_df[
                ranked_predictions_df['Predicted Closing Rank'] >= user_rank_val
            ]
            .sort_values(by='Predicted Closing Rank', ascending=True)
        )

        if ranked_results_df.empty:
            return {
                'status': 'error',
                'message': (
                    f"No colleges found with a predicted closing rank ≥ {user_rank_val}. "
                    "Consider increasing your expected rank (higher number) or broadening filters."
                )
            }

        # Merge quality metrics for filtering (same logic)
        if not getattr(self, 'combined_quality_df', pd.DataFrame()).empty:
            combined_filter_df = pd.merge(
                ranked_results_df,
                self.combined_quality_df,
                on=['Institute', 'Program'],
                how='left'
            )
        else:
            combined_filter_df = ranked_results_df.copy()

        score_cols_filter = [
            'Max Average CTC', 'mess_score', 'professor_score', 'campus_score',
            'placements_score_filter', 'infrastructure_score',
            'overall_aspect_score_filter'
        ]
        for col in score_cols_filter:
            if col not in combined_filter_df.columns:
                combined_filter_df[col] = 0
            combined_filter_df[col] = combined_filter_df[col].fillna(0)

        # Optional filters (CTC / placement score)
        if (min_ctc > 0 or min_placements_score > 0):
            final_filtered_results = self._filter_top_colleges_by_metrics(
                combined_filter_df,
                min_ctc=min_ctc,
                min_placements_score=min_placements_score
            )
        else:
            final_filtered_results = combined_filter_df

        if final_filtered_results.empty:
            return {
                'status': 'warning',
                'message': (
                    "Quality filters removed all candidates. "
                    "Try lowering min CTC/score or broadening other filters."
                ),
                'data': []
            }

        final_table_candidates = self._finalize_table(final_filtered_results)

        # IMPORTANT DIFFERENCE vs Apriori:
        # We do NOT compute association-rule boosts here.
        # The ordering is purely:
        #   - Quality metrics (Max Average CTC, overall_aspect_score_filter)
        #   - Then predicted Closing Rank

        result_list = final_table_candidates.head(10).to_dict('records')
        return {
            'status': 'success',
            'message': (
                'Top college recommendations based on Decision Tree predicted rank '
                'and quality metrics (no Apriori rule boosting).'
            ),
            'data': result_list
        }
