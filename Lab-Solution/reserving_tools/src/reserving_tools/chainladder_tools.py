"""Chainladder tools
"""

import os
import json
import chainladder as cl
import numpy as np
import pandas as pd
from toolkit import Utility


class Methodius(Utility):
    """Class for the use of the Chainladder package for GI Reserving

    ToDo:
    - Allow curve fitting specific link ratio exclusions (single and whole origin periods)
    - Add one pattern with zero development
    - Massively expand unit testing
    - Graphs of CYRIL-like development patterns
    - Destination for Patterns
    """

    # IEULR selections by origin period for use in the BF method
    ieulr_rngs : dict = {
        'long_tail' : [0]*9986 + [1]*10 + [0]*3,
        'short_tail' : [0]*9993 + [1]*5 + [0]*1,
        'default_tail' : [0]*9990 + [1]*7 + [0]*2,
        'override' : None
    }


    def __init__(self, trig: cl.Triangle,
                 exposure: str = None, tail_lngth: str = None):
        """Init dunder for the class
        """
        # Basic triangle object used across the class
        self.trig: cl.Triangle = trig

        self.t_types: list[str] = list(trig.columns.to_list())
        if len(self.t_types) < 1:
            raise ValueError('The provided triangle must have at least one valid reserving metric')

        # Metric used to scale BF a-priori averages. E.g. Premiums or Policy Counts
        self.exposure: str = None
        if exposure and exposure in self.t_types:
            self.exposure = exposure

        # Class tail length (for use in BF IEULR average range)
        self.tail_lngth: str = 'default'
        if tail_lngth and tail_lngth in ('short', 'long'):
            self.tail_lngth = tail_lngth

        self.n: int = trig.shape[2] # Number of origin periods within the triangle

        # For the storage of reserving parameters, assumptions, and selections
        self.res_db: dict = {
            'Development Patterns' : {},
            'Pattern Selection' : {key: 'simple' for key in list(trig.columns.to_list())},
            'IEULR Range' : {key: [] for key in list(trig.columns.to_list())},
            'BF IEULR' : {key: np.nan for key in list(trig.columns.to_list())},
            'BCL Model' : {key: cl.Chainladder() for key in list(trig.columns.to_list())},
            'ODP Summary' : {key: pd.DataFrame() for key in list(trig.columns.to_list())}
            }

        # For the storage of reserving ultimates
        self.df_results: pd.DataFrame = pd.DataFrame()

        # The Chainladder package requires a date to use as its 'Ultimate' time horizon
        # 2100 is set to ensure that no long-tailed classes risk getting cut off
        cl.options.set_option('ULT_VAL', '2100-12-31 23:59:59.999999999')



    @staticmethod
    def floor_ieulr_range(a_priori : list[int], n : int, min_periods: int = 2) -> list[int]:
        """Adjust a priori origin period selections to meet origin period constraints.

        Ensures the list of 0s and 1s matches `n` and includes at least
        `min_periods` active periods.

        Args:
            a_priori (list[int]): Initial selections as 0s and 1s.
            n (int): Number of origin periods.
            min_periods (int, optional): Minimum active periods. Defaults to 2.

        Returns:
            list[int]: list of 0s and 1s.
        """

        # If the required number of selections is less than the minimum
        # just return a list of 1s of the required length.
        if n <= min_periods:
            return [1]*n

        # Handle where inputs other than 0s and 1s are supplied
        a_priori = [int(round(i,0)) for i in a_priori if int(round(i,0)) in (0,1)]

        # Handle a_priori being of length less than n
        # by adding on enough 0s to make it up to length
        # Then pass into the main function
        if len(a_priori) < n:
            a_priori += [0]*(n - len(a_priori))

        # Keep only the last n entries in the list.
        # Once trimmed, ensure that at minimum number of periods are active.
        trimmed_sltn = a_priori[-n:]
        missing_counts: int = min_periods - sum(trimmed_sltn)

        # If there enough active periods, exit here.
        if missing_counts <= 0:
            return trimmed_sltn

        # Ensure that the range includes enough 1s to produce a valid average
        trimmed_sltn[:missing_counts] = [1]*missing_counts

        return trimmed_sltn



    @staticmethod
    def patterns_to_df(ptn : cl.Development, types : list[str]) -> pd.DataFrame:
        """Convert development patterns to a DataFrame.

        Transforms a chainladder Development object into a DataFrame of
        selected pattern types, converting cumulative factors to incremental.

        Args:
            ptn (cl.Development): Chainladder development pattern object.
            types (list[str]): List of triangle types to include.

        Returns:
            pd.DataFrame: DataFrame of patterns by period and type.
        """

        ptn_cdf = ptn.cdf_

        df_patt = ptn_cdf[types[0]].to_frame().melt(var_name='period', value_name=types[0])
        df_patt['period'] = df_patt['period'].str.replace('-Ult', '', regex=False).astype(int)

        if len(types) > 1:
            for index in range(len(types)-1):
                ptn_type = types[index+1]
                df_temp = ptn_cdf[ptn_type].to_frame().melt(
                    var_name='period', value_name=ptn_type)[ptn_type]
                df_patt = pd.concat((df_patt, df_temp), axis=1)

        for pattern_type in types:
            df_patt[pattern_type] = 1 / df_patt[pattern_type]

        return df_patt



    @staticmethod
    def fit_basic_ptns(trig: cl.Triangle) -> dict:
        """Fit basic development patterns to a triangle.

        Applies several averaging methods to a chainladder Triangle and
        returns the fitted Development objects.

        Args:
            trig (cl.Triangle): Triangle data for pattern fitting.

        Returns:
            dict: Dictionary of fitted cl.Development objects.
        """
        ptn_dict: dict = {}

        ptn_dict['simple'] = cl.Development(average='simple').fit_transform(trig)
        ptn_dict['volume'] = cl.Development(average='volume').fit_transform(trig)
        ptn_dict['regression'] = cl.Development(average='regression').fit_transform(trig)
        ptn_dict['olympic_vol'] = cl.Development(average='volume', drop_high=True, drop_low=True,
                                                  preserve=2).fit_transform(trig)
        ptn_dict['drop_vol2'] = cl.Development(average='volume', drop_high=2, drop_low=2,
                                                preserve=2).fit_transform(trig)
        ptn_dict['drop_low1'] = cl.Development(average='volume', drop_low=True,
                                                preserve=2).fit_transform(trig)
        ptn_dict['drop_low2'] = cl.Development(average='volume', drop_low=2,
                                                preserve=2).fit_transform(trig)
        ptn_dict['drop_high1'] = cl.Development(average='volume', drop_high=True,
                                                 preserve=2).fit_transform(trig)
        ptn_dict['drop_high2'] = cl.Development(average='volume', drop_high=2,
                                                 preserve=2).fit_transform(trig)

        return ptn_dict



    @staticmethod
    def fit_advanced_ptns(trig: cl.Triangle) -> dict:
        """Fit advanced development patterns to a triangle.

        Applies volume-based and parametric methods to a chainladder Triangle
        and returns the fitted Development objects.

        Args:
            trig (cl.Triangle): Triangle data for pattern fitting.

        Returns:
            dict: Dictionary of fitted cl.Development and cl.ClarkLDF objects.
        """
        ptn_dict: dict = {}

        ptn_dict['drop_below_1'] = cl.Development(average='volume',
                                                   drop_below=1.00).fit_transform(trig)
        ptn_dict['cap_1_to_10'] = cl.Development(average='volume', drop_below=1.00,
                                                  drop_above=10.00).fit_transform(trig)
        ptn_dict['loglogistic'] = cl.ClarkLDF(growth='loglogistic').fit_transform(trig)
        ptn_dict['weibull'] = cl.ClarkLDF(growth='weibull').fit_transform(trig)

        return ptn_dict



    def fit_curtailed_ptns(self, trig: cl.Triangle) -> dict:
        """Fit curtailed development patterns to a triangle.

        Args:
            trig (cl.Triangle): Triangle data for pattern fitting.

        Returns:
            dict: Dictionary of fitted cl.Development objects.
        """
        # Not yet used
        return {}



    def fit_patterns(self) -> None:
        """Fit multiple development patterns to loaded triangles.

        Combines prior, basic, advanced, and curtailed patterns into the
        results database under the key 'Development Patterns'.

        Returns:
            None
        """
        prior_ptns: dict = self.res_db.get('Development Patterns', {})
        simple_ptns: dict = self.fit_basic_ptns(self.trig)
        advanced_ptns: dict = self.fit_advanced_ptns(self.trig)
        curtailed_ptns: dict = self.fit_curtailed_ptns(self.trig)

        # Combine all the above dictionaries into a single, master dictionary
        all_ptns: dict = prior_ptns | simple_ptns | advanced_ptns | curtailed_ptns

        # Add these to the reserve database
        self.res_db['Development Patterns'] = all_ptns



    def select_patterns(self) -> None:
        """Select patterns with the lowest sum of squared residuals.

        Evaluates all fitted patterns and updates the selection in the
        results database.

        Returns:
            None
        """
        residual_dict: dict = {}
        dpt_ptns: dict = self.res_db.get('Development Patterns', {})

        for _, (ptn_name, ptn_obj) in enumerate(dpt_ptns.items()):
            ptn_dict: dict = {}

            try:
                df_residuals = ptn_obj.std_residuals_.to_frame()
            except AttributeError:
                # If there are no residuals, do not both to try and find the best pattern
                # Elsewhere, this will default to the 'simple' pattern fitted
                continue

            for t_type in self.t_types:
                if len(self.t_types) == 1:
                    residuals: list[float] = df_residuals
                else:
                    residuals: list[float] = df_residuals[t_type].tolist()
                sos: float = self.sum_all(map(lambda x : x*x, residuals))
                ptn_dict[t_type] = sos
            residual_dict[ptn_name] = ptn_dict

        for t_type in self.t_types:
            minimum_sos = 1e20
            self.res_db['Pattern Selection'][t_type] = None
            for _, (ptn_name, sos) in enumerate(residual_dict.items()):
                new_sos = sos.get(t_type, 1e21)
                if new_sos < minimum_sos:
                    minimum_sos = new_sos
                    self.res_db['Pattern Selection'][t_type] = ptn_name



    def override_pattern_selection(self, overrides: dict) -> None:
        """Override automatic pattern selection with manual input.

        Args:
            overrides (dict): Mapping of triangle types to pattern names.

        Returns:
            None
        """
        for _, (t_type, ptn_nme) in enumerate(overrides.items()):
            # Checks the validity of the overrides provided before implementing them
            if t_type in self.t_types and ptn_nme in self.res_db['Development Patterns']:
                self.res_db['Pattern Selection'][t_type] = ptn_nme
            # Various error handling to give useful messages to the user
            elif t_type in self.t_types:
                print(f'The override {ptn_nme} supplied for {t_type} is invalid')
            elif ptn_nme in self.res_db['Development Patterns']:
                print(f'The data type {t_type} supplied is invalid')
            else:
                print(f'Invalid data type {t_type} and pattern name {ptn_nme}')



    @classmethod
    def override_ieulr_range(cls, override: list[int]) -> None:
        """Override the IEULR range selection.

        By default, the IEULR average range is set by user-supplied the tail length.
        This function allows the user to override this selection. Note, this is class-level

        Args:
            override (list[int]): List of 0s and 1s indicating periods for IEULR derivation.

        Returns:
            None
        """
        vld = isinstance(override, list) and all(isinstance(x, (int, float)) for x in override)
        if vld:
            cls.ieulr_rngs['override'] = override



    def override_bf_ieulr(self, overrides: dict) -> None:
        """Override BCL-implied IEULR values with manual inputs.

        Args:
            overrides (dict): Mapping of triangle types to IEULR values. 
            Negative values are capped at 0.

        Returns:
            None
        """
        for _, (t_type, ieulr) in enumerate(overrides.items()):
            # The t_type must be valid and the ieulr provided must be a numeric
            # Negative IEULRs are prohibited.
            if t_type in self.t_types and isinstance(ieulr, (int, float)):
                self.res_db['BF IEULR'][t_type] = max(ieulr, 0.00)



    def get_patterns(self, ptn_name: str = None, t_type: str = None) -> pd.DataFrame:
        """Retrieve development patterns as a DataFrame.

        Args:
            ptn_name (str, optional): Pattern name to return for all triangle types.
            t_type (str, optional): Triangle type to return all patterns for.

        Returns:
            pd.DataFrame: DataFrame of selected patterns.
        """
        dev_ptns: dict = self.res_db.get('Development Patterns', {})
        if ptn_name and dev_ptns.get(ptn_name, None):
            df = self.patterns_to_df(dev_ptns.get(ptn_name), self.t_types)
            df['label'] = ptn_name
            return df

        if t_type and (t_type in self.t_types):
            for index, (pname, ptn_obj) in enumerate(dev_ptns.items()):
                if not index: # As 0 is falsey, no need for explicit comparison here
                    df = self.patterns_to_df(ptn_obj, [t_type])
                    df[pname] = df[t_type]
                    df['label'] = t_type
                    df = df[['period', 'label', pname]]
                else:
                    df_temp = self.patterns_to_df(ptn_obj, [t_type])
                    df_temp[pname] = df_temp[t_type]
                    df = pd.concat((df, df_temp[pname]), axis=1)
            return df

        return pd.DataFrame()



    def calc_bcl_ultimates(self) -> None:
        """Calculate BCL-implied ultimates for all triangles.

        Fits the selected pattern to each triangle and stores the results.

        Returns:
            None
        """

        for t_type in self.t_types:

            ptn_name: str = self.res_db.get('Pattern Selection', {}).get(t_type, 'simple')
            ptn_obj = self.res_db.get('Development Patterns', {}).get(ptn_name, cl.Development())
            bcl = cl.Chainladder().fit(ptn_obj)

            self.res_db['BCL Model'][t_type] = bcl

            self.df_results = pd.concat((
                self.df_results,
                bcl.ultimate_[t_type].to_frame().rename({'2100': 'bcl_'+t_type+'_ult'}, axis=1)
                ), axis=1)



    def _bf_no_exposure(self) -> None:
        """Calculate BF ultimates without an exposure metric.

        Assumes a fixed exposure across all origin periods and derives IEULR
        from the triangle's own long-term average.

        Returns:
            None
        """

        # Define a tempoary Data Frame to assist in the calculation of the BF IEULR
        bf_temp: pd.DataFrame = pd.DataFrame()

        for t_type in self.t_types:

            bcl_mdl: cl.Chainladder = self.res_db.get('BCL Model', {}).get(t_type, None)
            if bcl_mdl is None:
                continue

            bcl_ult: str = 'bcl_'+t_type+'_ult'
            if bcl_ult not in self.df_results.columns:
                continue

            bf_temp['bcl_ult'] = self.df_results[bcl_ult]
            n_origin: int = bf_temp.shape[0]

            # Calculate the weighted average loss across a number of cohorts
            ogn_slcts: list[int] = []
            if self.ieulr_rngs.get('override'):
                ogn_slcts = self.ieulr_rngs.get('override', [1]*9999)
            else:
                ogn_slcts: list[int] = self.ieulr_rngs.get(self.tail_lngth+'_tail', [1]*9999)
            ogn_slcts = self.floor_ieulr_range(ogn_slcts, n_origin)
            ieulr: float =  sum(bf_temp['bcl_ult']*ogn_slcts) / sum(ogn_slcts)
            self.res_db['BF IEULR'][t_type] = ieulr # No overrides when no exposure supplied
            self.res_db['IEULR Range'][t_type] = ogn_slcts

            # IEULR Ultimate
            bf_temp['ilr_'+t_type+'_ult'] = bf_temp['bcl_ult']*0 + ieulr

            bf_wgt = bcl_mdl.ultimate_[t_type] * 0 + ieulr # Used only to get the shape
            bf_mdl = cl.BornhuetterFerguson(apriori=1).fit(self.trig, sample_weight=bf_wgt)
            bf_ult = bf_mdl.ultimate_[t_type].to_frame()
            bf_ult = bf_ult.rename({'2100': 'bf_'+t_type+'_ult'}, axis=1)
            self.df_results = pd.concat(
                (self.df_results, bf_ult, bf_temp['ilr_'+t_type+'_ult']),
                axis=1)



    def _bf_with_exposure(self) -> None:
        """Calculate BF ultimates using an exposure metric.

        Derives IEULR based on exposure and applies overrides if provided.

        Returns:
            None
        """

        exp_mdl = self.res_db.get('BCL Model', {}).get(self.exposure).ultimate_[self.exposure]
        bcl_exp: pd.DataFrame = self.df_results['bcl_'+self.exposure+'_ult']

        n_origin: int = bcl_exp.shape[0]
        ogn_slcts: list[int] = []
        if self.ieulr_rngs.get('override'):
            ogn_slcts = self.ieulr_rngs.get('override', [1]*9999)
        else:
            ogn_slcts: list[int] = self.ieulr_rngs.get(self.tail_lngth+'_tail', [1]*9999)
        ogn_slcts = self.floor_ieulr_range(ogn_slcts, n_origin)

        for t_type in self.t_types:

            # Set up a temporary Data Frame for the calculations
            bf_temp: pd.DataFrame = pd.DataFrame(bcl_exp.copy(deep=True))
            bcl_ult: str = 'bcl_' + t_type + '_ult'
            if bcl_ult not in self.df_results.columns:
                continue
            bf_temp['bcl_ult'] = self.df_results[bcl_ult]
            bf_temp = pd.DataFrame(bf_temp)

            # Calculate the IEULR as the weighted average across a number of cohorts
            clm_sum: float = sum(bf_temp['bcl_ult']*ogn_slcts)
            exp_sum: float = sum(bf_temp['bcl_'+self.exposure+'_ult']*ogn_slcts)
            ieulr: float =  max(clm_sum / exp_sum, 0) # Starting point, subject to override
            self.res_db['IEULR Range'][t_type] = ogn_slcts

            # If an IEULR is already present, use that one instead of the one derived above
            a_priori_ieulr: float = self.res_db.get('BF IEULR', {}).get(t_type, None)
            if a_priori_ieulr and ~np.isnan(a_priori_ieulr):
                ieulr = a_priori_ieulr
            self.res_db['BF IEULR'][t_type] = ieulr

            # IEULR Ultimate
            bf_temp['ilr_'+t_type+'_ult'] = bf_temp['bcl_'+self.exposure+'_ult'] * ieulr

            # Finally, derive BF ultimates
            bf_wgt = exp_mdl * ieulr
            bf_mdl = cl.BornhuetterFerguson(apriori=1).fit(self.trig, sample_weight=bf_wgt)
            bf_ult = bf_mdl.ultimate_[t_type].to_frame()
            bf_ult = bf_ult.rename({'2100': 'bf_'+t_type+'_ult'}, axis=1)
            self.df_results = pd.concat(
                (self.df_results, bf_ult, bf_temp['ilr_'+t_type+'_ult']),
                axis=1)



    def calc_bf_ultimates(self) -> None:
        """Calculate BF-implied ultimates for all triangles.

        Uses exposure-based BF if available; otherwise defaults to no-exposure BF.

        Returns:
            None
        """
        if self.exposure and self.exposure in self.t_types:
            # Normal BF - using a proper exposure measure
            self._bf_with_exposure()
        else:
            # If no exposure metric provided, use the given t_type for its own
            # long-term average. This is the same mathematically as assuming a fixed
            # exposure (premium, policy counts, TSI...) across all the origin periods of 1.00
            self._bf_no_exposure()



    @staticmethod
    def _single_odp_bootstrapping(trig: cl.Triangle, t_type: str, n_boots: int) -> pd.DataFrame:
        """Perform ODP bootstrap for a single triangle type.

        Fits a bootstrap ODP model and summarises percentiles, mean, and variability.

        Args:
            trig (cl.Triangle): Triangle data.
            t_type (str): Triangle type to bootstrap.
            n_boots (int): Number of bootstrap simulations.

        Returns:
            pd.DataFrame: Summary statistics of bootstrap results.
        """

        try:
            df_odp: pd.DataFrame = cl.Chainladder().fit(
                cl.BootstrapODPSample(n_sims=n_boots, random_state=42).fit_transform(trig[t_type])
            ).ultimate_.to_frame()
        except (ValueError,):
            print(f'Unable to bootstrap for {t_type.title()}')
            df_odp: pd.DataFrame = pd.DataFrame()

        df_odp['Total'] = df_odp.sum(numeric_only=True, axis=1)

        df_summary = pd.DataFrame({
            '10th Percentile': df_odp.quantile(0.10),
            '25th Percentile': df_odp.quantile(0.25),
            'Mean': df_odp.mean(),
            '75th Percentile': df_odp.quantile(0.75),
            '90th Percentile': df_odp.quantile(0.90),
            'IQR over Mean': (df_odp.quantile(0.75) - df_odp.quantile(0.25)) / df_odp.mean(),
            'Coefficent of Variation': np.std(df_odp) / df_odp.mean()
        })

        return df_summary



    def run_odp_bootstrap(self, t_type: str = None, n_boots: int = 10_000):
        """Run ODP bootstrap for one or all triangle types.

        Args:
            t_type (str, optional): Specific triangle type to bootstrap. Defaults to None.
            n_boots (int, optional): Number of bootstrap simulations. Defaults to 10,000.

        Returns:
            None
        """

        if t_type is None or len(self.t_types) == 1:
            for t_ in self.t_types:
                df = self._single_odp_bootstrapping(self.trig, t_, n_boots)
                self.res_db['ODP Summary'][t_type] = df
        elif t_type in self.t_types:
            df = self._single_odp_bootstrapping(self.trig, t_type, n_boots)
            self.res_db['ODP Summary'][t_type] = df
        else:
            print(f'No bootstrapping. {t_type = } not found in {self.t_types}')



    @staticmethod
    def select_ultimate_method(df: pd.DataFrame, t_type: str) -> pd.DataFrame:
        """Select ultimate method based on development percentage.

        Chooses ILR, BF, BCL, or Current position for each origin period
        and calculates selected ultimates.

        Args:
            df (pd.DataFrame): DataFrame containing development and ultimate values.
            t_type (str): Triangle type for column selection.

        Returns:
            pd.DataFrame: Updated DataFrame with selections and differences.
        """

        development: list[float] = df['Development'].tolist()
        selections: list[str] = ['']*len(development)
        values: list[float] = [np.nan]*len(development)

        for index, dev_perc in enumerate(development):
            if dev_perc < 0.25:
                selections[index] = 'ILR'
                values[index] = df['ILR Ultimate ('+t_type.title()+')'].tolist()[index]
            elif dev_perc < 0.75:
                selections[index] = 'BF'
                values[index] = df['BF Ultimate ('+t_type.title()+')'].tolist()[index]
            elif dev_perc < 1.00:
                selections[index] = 'BCL'
                values[index] = df['BCL Ultimate ('+t_type.title()+')'].tolist()[index]
            else:
                selections[index] = 'Current'
                values[index] = df['Current Position ('+t_type.title()+')'].tolist()[index]

        df['Selection'] = selections
        df['Selected Ultimates ('+t_type.title()+')'] = values
        df['Ultimate - Current'] = values - df['Current Position ('+t_type.title()+')']

        return df



    @staticmethod
    def _reindex_origin(df: pd.DataFrame, n_dp: int = 2) -> pd.DataFrame:
        """Reindex DataFrame origin periods as fractional years.

        Converts date-based index to year fractions rounded to `n_dp` decimals.

        Args:
            df (pd.DataFrame): DataFrame to reindex.
            n_dp (int, optional): Decimal precision for year fractions. Defaults to 2.

        Returns:
            pd.DataFrame: DataFrame with updated index.
        """

        a_priori_index = df.index.to_list()
        timestamp_index = [pd.Timestamp(origin) for origin in a_priori_index]
        yearfrac_index = [float(round(ts.year + (ts.month-1)/12, n_dp)) for ts in timestamp_index]
        df.set_index(pd.Index(yearfrac_index), inplace=True)

        return df



    def _collate_results(self, t_type: str,
                        format_origin: bool = True,
                        add_total: bool = True) -> pd.DataFrame:
        """Collate reserving results for a given triangle type.

        Combines exposure, current position, development, and ultimate methods
        into a summary DataFrame with optional formatting and totals.

        Args:
            t_type (str): Triangle type to summarise.
            format_origin (bool, optional): Reindex origins as fractional years. Defaults to True.
            add_total (bool, optional): Add a total row. Defaults to True.

        Returns:
            pd.DataFrame: Summary of reserving results.
        """

        df_summary: pd.DataFrame = pd.DataFrame()

        # If results for an unrecognised t_type are asked for
        # return an empty Data Frame
        if t_type not in self.t_types:
            return df_summary

        # If an exposure metric is provided, add this first to the summary
        if self.exposure:
            df_exp = pd.DataFrame(self.df_results['bcl_'+self.exposure+'_ult'])
            df_exp.rename(
                columns={'bcl_'+self.exposure+'_ult':'Exposure ('+self.exposure.title()+')'},
                inplace=True)
            df_summary = pd.concat((df_summary, df_exp), axis=1)

        # Add the current position (leading diagonal) of the selected metric
        df_current = self.trig.latest_diagonal[t_type].to_frame()
        df_current['Current Position ('+t_type.title()+')'] = df_current[df_current.columns[0]]
        df_summary = pd.concat(
            (df_summary,
             df_current['Current Position ('+t_type.title()+')']),
             axis=1)

        # Adding development pattern
        ptn = self.get_patterns(t_type=t_type)[self.res_db.get('Pattern Selection').get(t_type)]
        df_summary['Development'] = [1.00] + ptn.tolist()[::-1]

        # Adding in BCL, ILR and BF ultimates
        ult_mthds = ('bcl', 'ilr', 'bf')

        # Allow for cases where the desired methods are not present in the results
        valid_mthds = self.df_results.columns.tolist()
        ult_mthds = [mthd for mthd in ult_mthds if mthd+'_'+t_type+'_ult' in valid_mthds]

        # Select the required results from the results data frame and rename
        col_nms = [method + '_' + t_type + '_ult' for method in ult_mthds]
        col_new = [method.upper()+' Ultimate ('+t_type.title()+')' for method in ult_mthds]
        df_ult = self.df_results[col_nms]
        df_ult = df_ult.rename(columns=dict(zip(col_nms, col_new)))
        df_ult['ILR Selections'] = self.res_db.get('IEULR Range', {}).get(t_type, [np.nan]*self.n)
        df_ult['ILR Input'] = self.res_db.get('BF IEULR', {}).get(t_type, [np.nan]*self.n)
        df_ult.insert(1, 'ILR Selections', df_ult.pop('ILR Selections'))
        df_ult.insert(2, 'ILR Input', df_ult.pop('ILR Input'))
        df_summary = pd.concat((df_summary, df_ult), axis=1)

        # Select an ultimate for each method based off each period's percent development
        df_summary = self.select_ultimate_method(df_summary, t_type)

        if self.exposure:
            ult = df_summary['Selected Ultimates ('+t_type.title()+')']
            exp = df_summary['Exposure ('+self.exposure.title()+')']
            df_summary['ULR'] = [u/e for u, e in zip(ult, exp)]

        if format_origin:
            df_summary = self._reindex_origin(df_summary)

        if add_total:
            df_summary.loc['Total'] = df_summary.sum(numeric_only=True, axis=0)
            if self.exposure:
                df_summary.loc['Total',
                               ['Development', 'ILR Selections', 'ILR Input', 'ULR']] = np.nan
            else:
                df_summary.loc['Total', ['Development', 'ILR Selections', 'ILR Input']] = np.nan

        return df_summary



    def export_results(self, xlsx_fp : str) -> None:
        """Export reserving results to an Excel workbook.

        Creates sheets for each triangle type, ODP bootstrap summaries,
        patterns, and full reserving database.

        Args:
            xlsx_fp (str): File path for the Excel workbook.

        Returns:
            None
        """

        writer = pd.ExcelWriter(xlsx_fp, engine='xlsxwriter')
        workbook=writer.book

        for t_type in self.t_types:
            worksheet=workbook.add_worksheet(t_type.title())
            writer.sheets[t_type.title()] = worksheet

            # Reserving outputs
            df_output: pd.DataFrame = self._collate_results(t_type)
            df_output.to_excel(
                writer, sheet_name=t_type.title(),
                startrow=0, startcol=0, index_label='Origin')

            # ODP Bootstrapping
            df_odp: pd.DataFrame = self.res_db.get('ODP Summary', {}).get(t_type, pd.DataFrame())
            if df_odp.shape[0] == df_output.shape[0] and df_odp.shape[1] > 0:
                df_odp.to_excel(
                writer, sheet_name=t_type.title(),
                startrow=0, startcol=df_output.shape[1]+2, index_label='Origin')

            # Patterns
            df_patterns = self.get_patterns(t_type=t_type).drop(['label'], axis=1).transpose()
            df_patterns.columns = df_patterns.iloc[0]
            df_patterns.drop(['period'], axis=0, inplace=True)
            df_patterns.to_excel(
                writer, sheet_name=t_type.title(),
                startrow=self.n+4, startcol=0, index_label='Pattern')

        # Wide table of all ultimates
        worksheet=workbook.add_worksheet('Reserving DB')
        writer.sheets['Reserving DB'] = worksheet
        self.df_results.to_excel(writer,sheet_name='Reserving DB',
                                 startrow=0 , startcol=0, index_label='Origin')

        # Long-form table of the input triangle
        worksheet=workbook.add_worksheet('Triangle')
        writer.sheets['Triangle'] = worksheet
        self.trig.to_frame().to_excel(writer,sheet_name='Triangle',
                                 startrow=0 , startcol=0, index=None)

        writer.close()
