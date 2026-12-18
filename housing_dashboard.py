# Kyle Espinosa
# ARC 500 - Programming with Python
# Pressor Junho Chun
# December 11, 2026

# Project 2 -- Housing Feasibility
# AI Used: ChatGPT


from pathlib import Path
from itertools import product
from math import radians, sin, cos, asin, sqrt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# =====================================================================
# 0. LOAD AND PREPARE DATA (Chapters 10–12)
# =====================================================================
DATA_FOLDER = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
FILES = {'construction':'regional_construction_costs.csv', 'tax':'property_tax.csv',
         'locations':'city_locations.csv', 'soft':'soft_costs.csv',
         'insurance':'insurance_costs.csv', 'maintenance':'maintenance_cost.csv',
         'management':'management_cost.csv', 'energy':'baseline_energy_consumption.csv',
         'strategies':'environmental_strategies.csv'}
# Draft inputs, NOT verified tariff data. Editable in the dashboard.
ELECTRICITY = {'California':0.30, 'Florida':0.13, 'Massachusetts':0.26, 'New York':0.20}
ACRE_SF = 43560
KBTU_PER_KWH = 3.412
COLORS = ['#B62936','#737373','#D9989D','#393939','#B9B9B9','#82303A','#E8C1C4']


def load_data(folder=DATA_FOLDER):
    data = {}
    for name, filename in FILES.items():
        df = pd.read_csv(Path(folder)/filename, skipinitialspace=True)
        df.columns = df.columns.str.strip().str.lower()
        for col in df.select_dtypes(include=['object','string']).columns:
            df[col] = df[col].str.strip()
        data[name] = df
    # Combine city information once, rather than repeat searches for every scenario.
    insurance = data['insurance'].copy()
    insurance['insurance_fallback'] = insurance['insurance_cost'].isna()
    insurance['monthly_insurance'] = insurance['insurance_cost'].fillna(insurance['state_average_insurance_cost'])
    markets = data['construction'].merge(data['locations'], on=['city','state'], validate='many_to_one')
    markets = markets.merge(data['tax'],on=['city','state'],validate='many_to_one')
    markets = markets.merge(insurance[['city','state','monthly_insurance','insurance_fallback']],on=['city','state'],validate='many_to_one')
    markets = markets.merge(data['energy'][['state','building_type','site_eui']],on=['state','building_type'],validate='many_to_one')
    markets = markets.merge(data['maintenance'],on='state',validate='many_to_one')
    if len(markets) != len(data['construction']) or markets.isna().any().any():
        raise ValueError('Missing or unmatched market data. Check city, state and building type keys.')
    if markets.duplicated(['city','state','building_type']).any():
        raise ValueError('Duplicate construction market records.')
    data['markets'] = markets
    data['lookup'] = markets.set_index(['city','state','building_type']).to_dict('index')
    data['soft_rate'] = float(data['soft']['default_rate'].sum())
    data['management_rate'] = float(data['management']['default_rate'].iloc[0])
    return data


def building_type(stories):
    # User definitions overlap at 8. Assign 8 to high-rise, consistently.
    if stories <= 3:
        return 'Low-rise'
    if stories <= 7:
        return 'Mid-rise'
    return 'High-rise'


def money(value):
    return f'${value:,.2f}' if value >= 0 else f'-${abs(value):,.2f}'


# =====================================================================
# 1. CAPABILITY 1 — BASELINE DEVELOPMENT COST
# =====================================================================
def capability_1(data, p):
    typ = building_type(p['stories'])
    market = data['lookup'][(p['city'],p['state'],typ)]
    gross_sf = p['units'] * p['unit_sf'] / p['efficiency']
    hard = gross_sf * market['cost_per_sf']
    soft = hard * data['soft_rate']
    footprint = gross_sf / p['stories']  # assumes equal-sized floor plates
    coverage = footprint / (p['acreage'] * ACRE_SF)
    return dict(building_type=typ, gross_sf=gross_sf, footprint=footprint,
                coverage=coverage, hard=hard, soft=soft, land=p['land'],
                total=hard+soft+p['land'], market=market,
                site_ok=coverage <= p['max_coverage']+1e-9)


# =====================================================================
# 2. CAPABILITY 2 — FINANCIAL AND ENVIRONMENTAL FEASIBILITY
# =====================================================================
def payment_factor(annual_interest, years):
    months = years * 12
    r = annual_interest / 12
    return 1/months if r == 0 else r / (1-(1+r)**(-months))


def package_from_names(data, state, names):
    rows = data['strategies']
    rows = rows[(rows['state']==state) & rows['upgrade'].isin(names)]
    if len(rows) != len(set(names)):
        raise ValueError('Missing or duplicate upgrade records.')
    # Multiplication avoids simple addition of overlapping reductions.
    # This is an assumption, not a building-energy simulation.
    reduction = 1 - np.prod(1 - rows['energy_reduction_rate'].to_numpy(float))
    return (float(rows['cost_per_unit'].sum()), float(reduction), tuple(rows['upgrade']))


def capability_2(data, p, goals, package, base=None):
    # Reused by Capability 3 so alternatives use exactly the same formulas.
    c = capability_1(data,p) if base is None else base
    m = c['market']
    n = p['units']
    cost_per_unit, reduction, upgrades = package
    upgrade_cost = n * cost_per_unit
    hard = c['hard'] + upgrade_cost
    soft = hard * data['soft_rate']
    total = hard + soft + p['land']
    incremental_cost = total - c['total']

    # Site EUI includes whole-building energy. Draft assumes all-electric.
    baseline_energy = c['gross_sf'] * m['site_eui']
    revised_energy = baseline_energy * (1-reduction)
    electric_rate = goals['electricity'][p['state']]
    baseline_bill = baseline_energy / KBTU_PER_KWH * electric_rate
    whole_savings = baseline_bill * reduction
    owner_savings = whole_savings * goals['owner_share']
    utilities = (baseline_bill-whole_savings)*goals['owner_share']/12 + n*goals['other_utilities']
    taxes = n*p['value_per_unit']*m['effective_tax_rate']/12
    if p.get('exact_annual_tax') is not None:
        taxes = p['exact_annual_tax']/12
    insurance = n*m['monthly_insurance']
    maintenance = n*m['maintenance_cost_per_unit']/12
    other = n*goals['other_expenses']

    # Planned loan is based on revised development cost; equity/grants are not rent.
    loan = total * p['loan_fraction']
    installment = loan * payment_factor(p['interest'],p['years']) if loan else 0.0
    equity = goals['personal_equity']+goals['investor_equity']+goals['grants']
    funding = loan + equity
    funding_gap = max(0.0,total-funding)
    revenue = n*goals['rent']*(1-goals['vacancy'])
    management = revenue*data['management_rate']
    fixed = taxes+insurance+maintenance+utilities+other+installment
    recurring = fixed+management
    cash_flow = revenue-recurring
    # Algebraic solution: management fee depends on collected rental revenue.
    required_rent = (fixed+goals['surplus'])/(n*(1-goals['vacancy'])*(1-data['management_rate']))
    budget_gap = goals['budget']-total
    financial_ok = budget_gap >= -0.01 and funding_gap <= 0.01 and cash_flow >= goals['surplus']-0.01
    environmental_ok = reduction >= goals['target']-1e-9
    return dict(**p, building_type=c['building_type'], gross_sf=c['gross_sf'],
        coverage=c['coverage'], site_ok=c['site_ok'], rate=m['cost_per_sf'],
        hard=hard,soft=soft,total=total,base_total=c['total'],upgrade_cost=upgrade_cost,
        incremental_cost=incremental_cost,strategies=upgrades,reduction=reduction,
        eui=m['site_eui'],revised_eui=m['site_eui']*(1-reduction),
        baseline_energy=baseline_energy,revised_energy=revised_energy,
        whole_savings=whole_savings,owner_savings=owner_savings,baseline_bill=baseline_bill,
        taxes=taxes,insurance=insurance,insurance_fallback=m['insurance_fallback'],
        maintenance=maintenance,utilities=utilities,management=management,other=other,
        installment=installment,loan=loan,funding=funding,funding_gap=funding_gap,
        budget_gap=budget_gap,revenue=revenue,recurring=recurring,
        operating_expenses=recurring-installment,cash_flow=cash_flow,required_rent=required_rent,
        financial_ok=financial_ok,environmental_ok=environmental_ok,
        feasible=financial_ok and environmental_ok and c['site_ok'])


# =====================================================================
# 3. CAPABILITY 3 — NEARBY MARKETS AND SCENARIO SEARCH
# =====================================================================
def distance_miles(lat1,lon1,lat2,lon2):
    # Haversine: use geographic angles, not Euclidean distance in degrees.
    a,b = radians(lat1),radians(lat2)
    h = sin((b-a)/2)**2 + cos(a)*cos(b)*sin(radians(lon2-lon1)/2)**2
    return 3958.76*2*asin(sqrt(min(1,max(0,h))))


def nearby_markets(data,p,goals,radius,names):
    base = capability_1(data,p)
    m = base['market']
    rows = data['markets'][data['markets']['building_type']==base['building_type']].copy()
    rows['distance_miles'] = [distance_miles(m['latitude'],m['longitude'],lat,lon)
                              for lat,lon in zip(rows['latitude'],rows['longitude'])]
    rows = rows[(rows['distance_miles'] <= radius) & ~((rows['city']==p['city']) & (rows['state']==p['state']))].copy()
    rows['market'] = rows['city']+', '+rows['state']
    rows['construction_savings'] = (m['cost_per_sf']-rows['cost_per_sf'])*base['gross_sf']
    # Indicative operating expenses only: same size, rent and completed value/unit.
    # Site-specific land, market value, and financing are supplied separately below.
    rates = {s:package_from_names(data,s,names)[1] for s in rows['state'].unique()}
    energy_reduction = rows['state'].map(rates)
    utilities = base['gross_sf']*rows['site_eui']/KBTU_PER_KWH*rows['state'].map(goals['electricity'])*(1-energy_reduction)*goals['owner_share']/12
    rows['monthly_opex'] = (p['units']*(p['value_per_unit']*rows['effective_tax_rate']/12 + rows['monthly_insurance'] + rows['maintenance_cost_per_unit']/12 + goals['other_expenses'] + goals['other_utilities']) + utilities + p['units']*goals['rent']*(1-goals['vacancy'])*data['management_rate'])
    return rows.sort_values(['cost_per_sf','distance_miles']).reset_index(drop=True)


def efficient_packages(data,state,allowed):
    rows = data['strategies']
    rows = rows[(rows['state']==state)&rows['upgrade'].isin(allowed)]
    names = rows['upgrade'].to_numpy()
    costs = rows['cost_per_unit'].to_numpy(float)
    rates = rows['energy_reduction_rate'].to_numpy(float)
    # Chapter 11: NumPy vectorized parameter sweep, 15 measures = 32,768 sets.
    if len(names)>20:
        raise ValueError('Limit draft search to 20 strategies.')
    masks = ((np.arange(2**len(names),dtype=np.uint32)[:,None] >> np.arange(len(names),dtype=np.uint32)) & 1).astype(bool)
    total = masks @ costs
    reduction = 1-np.prod(np.where(masks,1-rates,1),axis=1)
    order = np.lexsort((-reduction,total))
    frontier=[]
    best=-1.0
    # Keep packages which improve reduction at a given or increasing cost.
    for i in order:
        if reduction[i]>best+1e-10:
            frontier.append((float(total[i]),float(reduction[i]),tuple(names[masks[i]])))
            best=reduction[i]
    return frontier


def rank_key(r,goals):
    violations = (max(0,-r['budget_gap'])/max(goals['budget'],1) +
                  r['funding_gap']/max(r['total'],1) +
                  max(0,r['required_rent']-goals['rent'])/max(goals['rent'],1) +
                  max(0,goals['target']-r['reduction']) +
                  max(0,r['coverage']-r['max_coverage']))
    priority = (-r['reduction'],r['required_rent']) if goals['priority']=='Environmental' else (r['required_rent'],-r['reduction'])
    return (not r['feasible'],0 if r['feasible'] else violations,*priority,r['total'])


def capability_3(data,p,goals,original,sites,units_options,sf_options,eff_options,story_options,finance_options,allowed,change_upgrades):
    packages={}
    for site in sites:
        state=site['state']
        if state not in packages:
            if change_upgrades:
                packages[state]=efficient_packages(data,state,allowed)
            else:
                packages[state]=[package_from_names(data,state,original['strategies'])]
    results=[]
    for site,n,sf,eff,stories,fin in product(sites,units_options,sf_options,eff_options,story_options,finance_options):
        candidate=dict(p,**site)
        candidate.update(units=n,unit_sf=sf,efficiency=eff,stories=stories,
                         loan_fraction=fin[0],interest=fin[1],years=fin[2])
        # An exact tax bill is not transferable to a different building configuration.
        if any(candidate[k]!=p[k] for k in ['city','state','units','unit_sf','efficiency','stories','acreage']):
            candidate['exact_annual_tax']=None
        base=capability_1(data,candidate)
        for package in packages[candidate['state']]:
            results.append(capability_2(data,candidate,goals,package,base))
    # Original always remains an option, even if no proposed change improves it.
    results.append(original)
    unique={}
    for r in results:
        key=tuple(r[k] for k in ['city','state','acreage','land','value_per_unit','units','unit_sf','efficiency','stories','loan_fraction','interest','years','strategies'])
        unique[key]=r
    return sorted(unique.values(),key=lambda r:rank_key(r,goals))


# =====================================================================
# 4. VISUALIZATION (Chapter 15 — Plotly)
# =====================================================================
def style(fig):
    fig.update_layout(template='plotly_white',margin=dict(l=10,r=15,t=55,b=15),
                      font=dict(family='Arial',size=13,color='#262626'),height=365,
                      paper_bgcolor='#FFFFFF',plot_bgcolor='#FFFFFF',
                      legend_title_text='',hoverlabel=dict(namelength=-1))
    return fig


def bar_chart(frame,x,y,title,color=None,orientation=None):
    fig=px.bar(frame,x=x,y=y,color=color,title=title,orientation=orientation,
               barmode='group',color_discrete_sequence=COLORS)
    return style(fig)


def cost_charts(c):
    frame=pd.DataFrame({'Cost':['Hard costs','Soft costs','Land costs'],
                        'USD':[c['hard'],c['soft'],c['land']]})
    bar=bar_chart(frame,'Cost','USD','Development cost breakdown','Cost')
    bar.update_layout(showlegend=False); bar.update_yaxes(tickprefix='$')
    pie=px.pie(frame,names='Cost',values='USD',title='Share of total development cost',
               color_discrete_sequence=COLORS,hole=.35)
    pie.update_traces(textinfo='percent+label',hovertemplate='%{label}: $%{value:,.0f}<extra></extra>')
    return bar,style(pie)


EXPENSES={'Loan payments':'installment','Property tax':'taxes','Insurance':'insurance',
          'Maintenance':'maintenance','Owner utilities':'utilities','Management':'management','Other / reserves':'other'}


def expense_chart(r):
    f=pd.DataFrame({'Expense':list(EXPENSES),'Monthly USD':[r[k] for k in EXPENSES.values()]})
    fig=bar_chart(f,'Monthly USD','Expense','Monthly cash outflows','Expense','h')
    fig.update_layout(showlegend=False); fig.update_xaxes(tickprefix='$'); return fig


def savings_chart(r):
    years=np.array([0,1,2,5,10])
    fig=go.Figure()
    fig.add_scatter(x=years,y=years*r['owner_savings'],name='Owner gross energy savings',mode='lines+markers',line=dict(color=COLORS[0],width=3))
    fig.add_scatter(x=years,y=years*r['owner_savings']-r['incremental_cost'],name='Net after added hard + soft cost',mode='lines+markers',line=dict(color=COLORS[1],width=3))
    fig.add_hline(y=0,line_dash='dot',line_color='#8F969A')
    fig.update_layout(title='Cumulative energy savings vs. upgrade investment',xaxis_title='Years',yaxis_title='USD',yaxis_tickprefix='$')
    return style(fig)


def compare_chart(original,best,items,title,unit='USD'):
    frame=pd.DataFrame([{'Metric':label,'Scenario':scenario,unit:r[key]}
                        for label,key in items for scenario,r in [('Original',original),('Alternative',best)]])
    fig=bar_chart(frame,'Metric',unit,title,'Scenario')
    if unit=='USD': fig.update_yaxes(tickprefix='$')
    return fig


# =====================================================================
# 4B. FINANCIAL PRO FORMA (Capability 3)
# =====================================================================
def proforma_rows(data, original, alternative, goals):
    """Build an auditable, side-by-side model using existing scenario results.

    Dollar expenses are positive; the revenue and NOI sections explicitly
    subtract them. Monthly and annual amounts are stabilized, not a lease-up
    forecast. No new costs or income streams are assumed here.
    """
    rows = []
    def section(title):
        rows.append(dict(section=title, item='', basis='', original=None,
                         alternative=None, difference=None, fmt='text', kind='section'))
    def line(label, basis, fn, fmt='money', kind='normal'):
        a, b = fn(original), fn(alternative)
        diff = (b-a) if fmt != 'text' and a is not None and b is not None else None
        rows.append(dict(section='', item=label, basis=basis, original=a,
                         alternative=b, difference=diff, fmt=fmt, kind=kind))
    def value(key, factor=1):
        return lambda r: r[key]*factor
    def market(r):
        return data['lookup'][(r['city'], r['state'], r['building_type'])]
    def ratio(a,b):
        return a/b if b else None
    def noi(r):
        return r['revenue']-r['operating_expenses']

    section('01  |  PROJECT & UNDERWRITING ASSUMPTIONS')
    line('Location','Construction market',lambda r: r['city']+', '+r['state'],'text')
    line('Building type','Height classification',lambda r:r['building_type'],'text')
    line('Stories','Floors',value('stories'),'integer')
    line('Number of units','Apartments',value('units'),'integer')
    line('Average apartment area','SF / unit',value('unit_sf'),'number')
    line('Net-to-gross efficiency','Rentable area / gross area',value('efficiency'),'percent')
    line('Gross floor area','SF',value('gross_sf'),'number')
    line('Site acreage','Acres',value('acreage'),'number')
    line('Estimated footprint','SF',lambda r:r['gross_sf']/r['stories'],'number')
    line('Estimated site coverage','Footprint / site area',value('coverage'),'percent')
    line('Maximum site coverage','Assumed screen',value('max_coverage'),'percent')
    line('Regional hard cost rate','USD / gross SF',value('rate'))
    line('Soft cost allowance','% of revised hard costs',lambda r:data['soft_rate'],'percent')
    line('Completed property value','User estimate',lambda r:r['value_per_unit']*r['units'])
    line('Property tax benchmark','% of completed value',lambda r:market(r)['effective_tax_rate'],'percent')
    line('Property tax basis','Benchmark or override',lambda r:'User-entered annual tax' if r.get('exact_annual_tax') is not None else 'Regional benchmark','text')
    line('Property insurance','USD / unit / month',lambda r:market(r)['monthly_insurance'])
    line('Insurance basis','Metro or state fallback',lambda r:'State average' if r['insurance_fallback'] else 'Metro benchmark','text')
    line('Maintenance','USD / unit / year',lambda r:market(r)['maintenance_cost_per_unit'])
    line('Management fee','% of effective rental income',lambda r:data['management_rate'],'percent')
    line('Electricity rate','USD / kWh (draft)',lambda r:goals['electricity'][r['state']],'rate')
    line('Owner-paid electricity share','% of whole-building electricity',lambda r:goals['owner_share'],'percent')
    line('Other owner utilities','USD / unit / month',lambda r:goals['other_utilities'])
    line('Other expenses / reserves','USD / unit / month',lambda r:goals['other_expenses'])
    line('Desired rent','USD / unit / month',lambda r:goals['rent'])
    line('Vacancy allowance','% of potential rent',lambda r:goals['vacancy'],'percent')
    line('Desired cash surplus','USD / building / month',lambda r:goals['surplus'])
    line('Primary objective','Ranking priority',lambda r:goals['priority'],'text')

    section('02  |  DEVELOPMENT BUDGET — USES OF FUNDS')
    line('Base hard construction costs','Gross SF × regional rate',lambda r:r['hard']-r['upgrade_cost'])
    line('Environmental upgrades','Additional hard cost',value('upgrade_cost'))
    for upgrade in sorted(set(original['strategies']) | set(alternative['strategies'])):
        def upgrade_amount(r, name=upgrade):
            if name not in r['strategies']:
                return 0.0
            t = data['strategies']
            row=t[(t['state']==r['state']) & (t['upgrade']==name)].iloc[0]
            return float(row['cost_per_unit'])*r['units']
        line('    '+upgrade,'Included in upgrade subtotal',upgrade_amount,kind='detail')
    line('Total hard costs','Base + environmental upgrades',value('hard'),kind='subtotal')
    for _, row in data['soft'].iterrows():
        rate = float(row['default_rate'])
        line('    '+row['category'],f'{rate:.1%} of revised hard costs',lambda r, rate=rate:r['hard']*rate,kind='detail')
    line('Total soft costs','Sum of individual soft cost allowances',value('soft'),kind='subtotal')
    line('Land acquisition','Site-specific user estimate',value('land'))
    line('TOTAL DEVELOPMENT COST','Hard + soft + land',value('total'),kind='total')
    line('Development cost per apartment','Total / units',lambda r:r['total']/r['units'])
    line('Development cost per gross SF','Total / gross SF',lambda r:r['total']/r['gross_sf'])
    line('Maximum development budget','User constraint',lambda r:goals['budget'])
    line('Budget surplus / (deficit)','Budget less total uses',value('budget_gap'),kind='subtotal')

    section('03  |  CAPITAL STACK — SOURCES OF FUNDS')
    line('Loan-to-cost','Planned debt / total cost',value('loan_fraction'),'percent')
    line('Annual loan interest','Amortizing debt',value('interest'),'percent')
    line('Loan amortization term','Years',value('years'),'integer')
    line('Loan principal','Loan-to-cost × total uses',value('loan'))
    line('Personal equity','User-provided funding',lambda r:goals['personal_equity'])
    line('Investor equity','User-provided funding',lambda r:goals['investor_equity'])
    line('Grants / subsidies','User-provided funding',lambda r:goals['grants'])
    line('TOTAL AVAILABLE FUNDING','Debt + equity + grants',value('funding'),kind='total')
    line('Funding shortfall','Unfunded development cost',value('funding_gap'),kind='subtotal')
    line('Excess planned funding','Available funding above uses',lambda r:max(0,r['funding']-r['total']))

    for period, factor in [('MONTHLY',1),('ANNUAL',12)]:
        section(('04' if factor==1 else '05')+'  |  '+period+' STABILIZED OPERATING PRO FORMA')
        line('Gross potential rental income','Units × desired rent',lambda r:r['units']*goals['rent']*factor)
        line('Less: vacancy loss','Potential rent × vacancy rate',lambda r:r['units']*goals['rent']*goals['vacancy']*factor)
        line('Effective gross income (EGI)','Potential rent less vacancy',value('revenue',factor),kind='subtotal')
        line('Property taxes','Completed value × effective rate, or override',value('taxes',factor))
        line('Property insurance','Monthly premium × units',value('insurance',factor))
        line('Maintenance and repairs','Annual benchmark × units',value('maintenance',factor))
        line('Property management','EGI × management fee',value('management',factor))
        line('Owner-paid electricity','After energy upgrades',lambda r:(r['utilities']-r['units']*goals['other_utilities'])*factor)
        line('Other owner utilities','User allowance × units',lambda r:r['units']*goals['other_utilities']*factor)
        line('Other expenses / reserves','User allowance × units',value('other',factor))
        line('Total operating outflows','Excludes debt service; includes entered reserves',value('operating_expenses',factor),kind='subtotal')
        line('Modeled net operating income (NOI)','EGI less modeled operating outflows',lambda r:noi(r)*factor,kind='subtotal')
        line('Debt service','Principal + interest installments',value('installment',factor))
        line('Total recurring cash outflows','Operating outflows + debt service',value('recurring',factor))
        line('NET CASH FLOW BEFORE INCOME TAX','EGI less recurring outflows',value('cash_flow',factor),kind='total')
        line('Target cash surplus','User cash flow target',lambda r:goals['surplus']*factor)
        line('Cash surplus above / (below) target','Net cash flow less target',lambda r:(r['cash_flow']-goals['surplus'])*factor)

    section('06  |  FEASIBILITY & RETURN INDICATORS')
    line('Break-even monthly rent / unit','Zero cash surplus, after vacancy & management',lambda r:r['required_rent']-goals['surplus']/(r['units']*(1-goals['vacancy'])*(1-data['management_rate'])))
    line('Required monthly rent / unit','Includes desired cash surplus',value('required_rent'),kind='total')
    line('Rent headroom / (shortfall)','Desired rent less required rent',lambda r:goals['rent']-r['required_rent'])
    line('Operating expense ratio','Operating outflows / EGI',lambda r:ratio(r['operating_expenses'],r['revenue']),'percent')
    line('Debt service coverage ratio (DSCR)','Modeled NOI / debt service',lambda r:ratio(noi(r),r['installment']),'multiple')
    line('Modeled capitalization rate','Annual modeled NOI / completed value',lambda r:ratio(noi(r)*12,r['value_per_unit']*r['units']),'percent')
    line('Modeled yield on development cost','Annual modeled NOI / total cost',lambda r:ratio(noi(r)*12,r['total']),'percent')
    line('Budget test','Within maximum budget',lambda r:'PASS' if r['budget_gap']>=-.01 else 'FAIL','text')
    line('Funding test','No funding shortfall',lambda r:'PASS' if r['funding_gap']<=.01 else 'FAIL','text')
    line('Rent and cash flow test','Cash flow meets desired surplus',lambda r:'PASS' if r['cash_flow']>=goals['surplus']-.01 else 'FAIL','text')
    line('Financial feasibility','Budget + funding + cash flow',lambda r:'PASS' if r['financial_ok'] else 'FAIL','text')
    line('Environmental feasibility','Meets EUI reduction target',lambda r:'PASS' if r['environmental_ok'] else 'FAIL','text')
    line('Site coverage test','Preliminary footprint screen',lambda r:'PASS' if r['site_ok'] else 'FAIL','text')
    line('OVERALL PROJECT FEASIBILITY','All modeled constraints',lambda r:'PASS' if r['feasible'] else 'FAIL','text',kind='total')

    section('07  |  ENVIRONMENTAL INVESTMENT & SAVINGS')
    line('Baseline site EUI','kBtu / SF / year',value('eui'),'number')
    line('Revised site EUI','kBtu / SF / year',value('revised_eui'),'number')
    line('Target EUI reduction','User target',lambda r:goals['target'],'percent')
    line('Estimated EUI reduction','Multiplicative upgrade model',value('reduction'),'percent')
    line('Baseline whole-building energy','kBtu / year',value('baseline_energy'),'integer')
    line('Revised whole-building energy','kBtu / year',value('revised_energy'),'integer')
    line('Additional hard + soft cost','Incremental environmental investment',value('incremental_cost'))
    line('Annual whole-building energy savings','Includes tenant-paid electricity',value('whole_savings'))
    line('Annual owner electricity savings','Owner share only',value('owner_savings'))
    line('Simple owner payback','Incremental cost / annual owner savings (years)',lambda r:ratio(r['incremental_cost'],r['owner_savings']),'number')
    for y in (1,2,5,10):
        line(f'Owner gross savings — year {y}','Cumulative, constant prices',value('owner_savings',y))
        line(f'Owner net savings — year {y}','Cumulative savings less added investment',lambda r,y=y:r['owner_savings']*y-r['incremental_cost'],kind='subtotal' if y==10 else 'normal')
    return rows


def proforma_format(value, fmt, difference=False):
    if value is None:
        return '—'
    if fmt=='text':
        return str(value)
    if fmt=='percent':
        return f'{value*100:+.2f} pp' if difference else f'{value:.2%}'
    if fmt=='money' or fmt=='rate':
        decimals=3 if fmt=='rate' else 2
        # Parentheses follow accounting convention for negative amounts.
        val=f'${abs(value):,.{decimals}f}'
        return f'({val})' if value<0 else val
    if fmt=='multiple':
        return f'{value:+.2f}x' if difference else f'{value:.2f}x'
    return f'{value:,.0f}' if fmt=='integer' else f'{value:,.2f}'


def proforma_html(rows):
    """Spreadsheet-like report with gridlines, section bands and totals."""
    from html import escape
    h = ['<div class="proforma-wrap"><table class="proforma"><thead><tr>',
         '<th>LINE ITEM</th><th>CALCULATION / BASIS</th><th>ORIGINAL</th>',
         '<th>RECOMMENDED / ALTERNATIVE</th><th>CHANGE (ALT − ORIG)</th></tr></thead><tbody>']
    for row in rows:
        kind=row['kind']
        if kind=='section':
            h.append('<tr class="section"><td colspan="5">'+escape(row['section'])+'</td></tr>')
            continue
        h.append(f'<tr class="{kind}"><td>{escape(row["item"])}</td><td>{escape(row["basis"])}</td>')
        for col in ('original','alternative','difference'):
            val=row[col]
            status=' fail' if val=='FAIL' else (' pass' if val=='PASS' else '')
            alignment=' textval' if row['fmt']=='text' else ''
            h.append(f'<td class="value{status}{alignment}">'+escape(proforma_format(val,row['fmt'],col=='difference'))+'</td>')
        h.append('</tr>')
    h.append('</tbody></table></div>')
    return ''.join(h)


def proforma_csv(rows):
    """Excel-readable CSV with unformatted numeric values (snapshot, not formulas)."""
    records=[]
    section=''
    for row in rows:
        if row['kind']=='section':
            section=row['section']
            continue
        unit={'money':'USD','rate':'USD/kWh','percent':'decimal fraction; change in fraction','number':'number','integer':'count','multiple':'ratio','text':'text'}[row['fmt']]
        records.append({'Section':section,'Line item':row['item'].strip(),'Calculation / basis':row['basis'],
                        'Value format':unit,'Original':row['original'],'Alternative':row['alternative'],
                        'Change (alternative - original)':row['difference']})
    return pd.DataFrame(records).to_csv(index=False,float_format='%.6f').encode('utf-8-sig')


def proforma_pdf(rows, original, alternative):
    """Export the same pro forma rows as a paginated, print-ready PDF.

    No screenshots, browser printing or temporary files are needed. ReportLab
    lays out searchable text and vector gridlines on US Letter landscape pages.
    The complete report is retained at a readable size, even across pages.
    """
    from io import BytesIO
    from xml.sax.saxutils import escape
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, PageBreak

    red = colors.HexColor('#A82430')
    ink = colors.HexColor('#202124')
    muted = colors.HexColor('#606060')
    grid = colors.HexColor('#DEDEDE')
    green = colors.HexColor('#24623C')
    white = colors.white
    width, height = landscape(letter)
    margin = 30
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=(width, height), leftMargin=margin,
                            rightMargin=margin, topMargin=88, bottomMargin=44,
                            title='Multifamily Development | Financial Feasibility Model',
                            author='ARC 500 | Development Feasibility Lab')
    # SimpleDocTemplate's frame reserves 6 pt of padding on each edge.
    usable_width = doc.width - 12
    usable_height = doc.height - 12
    col_widths = [174, 201, 115, 115, usable_width - 605]
    status = 'RECOMMENDED SCENARIO' if alternative['feasible'] else 'CLOSEST TESTED ALTERNATIVE (NOT FEASIBLE)'
    locations = f"{original['city']}, {original['state']}  |  {alternative['city']}, {alternative['state']}"
    header = dict(kind='header')

    def paragraph(value, *, bold=False, color=ink, align=0, size=9.2, indent=0):
        # Escape all user/data text before passing it to ReportLab's markup parser.
        text = escape(str(value).strip()).replace('\n', '<br/>')
        style = ParagraphStyle('cell', fontName='Helvetica-Bold' if bold else 'Helvetica',
                               fontSize=size, leading=size+2, textColor=color,
                               alignment=align, leftIndent=indent, splitLongWords=True)
        return Paragraph(text or ' ', style)

    def make_table(records):
        cells, commands = [], [
            ('VALIGN',(0,0),(-1,-1),'MIDDLE'),
            ('LEFTPADDING',(0,0),(-1,-1),6), ('RIGHTPADDING',(0,0),(-1,-1),6),
            ('TOPPADDING',(0,0),(-1,-1),2.6), ('BOTTOMPADDING',(0,0),(-1,-1),2.6),
            ('GRID',(0,0),(-1,-1),0.35,grid),
        ]
        for i, row in enumerate(records):
            kind = row['kind']
            if kind == 'header':
                labels = ['LINE ITEM','CALCULATION / BASIS','ORIGINAL','ALTERNATIVE','CHANGE (ALT - ORIG)']
                cells.append([paragraph(v,bold=True,color=white,size=8.7,align=2 if j>=2 else 0)
                              for j,v in enumerate(labels)])
                commands.append(('BACKGROUND',(0,i),(-1,i),colors.HexColor('#292929')))
            elif kind == 'section':
                cells.append([paragraph(row['section'],bold=True,color=white,size=9.3),'','','',''])
                commands.extend([('SPAN',(0,i),(-1,i)),('BACKGROUND',(0,i),(-1,i),red),
                                 ('TOPPADDING',(0,i),(-1,i),4),('BOTTOMPADDING',(0,i),(-1,i),4)])
            else:
                strong = kind in ('subtotal','total')
                text_color = colors.HexColor('#741923') if kind=='total' else ink
                vals = [paragraph(row['item'],bold=strong,color=text_color,indent=10 if kind=='detail' else 0),
                        paragraph(row['basis'],color=muted,size=9.0)]
                for key in ('original','alternative','difference'):
                    value = row[key]
                    is_status = isinstance(value,str) and value in ('PASS','FAIL')
                    color = (green if value=='PASS' else red) if is_status else text_color
                    vals.append(paragraph(proforma_format(value,row['fmt'],key=='difference'),
                                          bold=strong or is_status,color=color,
                                          align=0 if row['fmt']=='text' else 2))
                cells.append(vals)
                if kind == 'total':
                    commands.extend([('BACKGROUND',(0,i),(-1,i),colors.HexColor('#FBECEE')),
                                     ('LINEABOVE',(0,i),(-1,i),1.1,red)])
                elif kind == 'subtotal':
                    commands.extend([('BACKGROUND',(0,i),(-1,i),colors.HexColor('#F4F4F4')),
                                     ('LINEABOVE',(0,i),(-1,i),0.6,colors.HexColor('#AAAAAA'))])
                elif i % 2 == 0:
                    commands.append(('BACKGROUND',(0,i),(-1,i),colors.HexColor('#FAFAFA')))
        table = Table(cells,colWidths=col_widths,repeatRows=1,hAlign='LEFT')
        table.setStyle(TableStyle(commands))
        return table

    def row_height(row):
        return make_table([row]).wrap(usable_width,usable_height)[1]

    # Paginate by measured row height, not by an arbitrary fixed row count.
    # Repeat headings on each page and keep a section heading with its first row.
    pages = []
    page = [header]
    used = row_height(header)
    section = None
    heights = [row_height(row) for row in rows]
    for i, row in enumerate(rows):
        required = heights[i]
        if row['kind']=='section' and i+1<len(rows):
            required += heights[i+1]
        if used + required > usable_height - 1 and len(page)>1:
            pages.append(page)
            page = [header]
            used = row_height(header)
            if row['kind']!='section' and section:
                continued = dict(kind='section',section=section+'  (continued)')
                page.append(continued)
                used += row_height(continued)
        page.append(row)
        used += heights[i]
        if row['kind']=='section':
            section = row['section']
    if len(page)>1:
        pages.append(page)

    story=[]
    for i, records in enumerate(pages):
        if i:
            story.append(PageBreak())
        story.append(make_table(records))

    def page_decoration(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(red)
        canvas.rect(margin+6,height-25,usable_width,3,fill=1,stroke=0)
        canvas.setFont('Helvetica-Bold',17)
        canvas.setFillColor(ink)
        canvas.drawString(margin+6,height-47,'Financial Feasibility Model | Development Pro Forma')
        canvas.setFont('Helvetica',9.5)
        canvas.setFillColor(muted)
        canvas.drawString(margin+6,height-62,locations)
        canvas.setFont('Helvetica-Bold',8.2)
        canvas.setFillColor(red)
        canvas.drawString(margin+6,height-76,status)
        canvas.setFont('Helvetica',8.2)
        canvas.setFillColor(muted)
        canvas.drawRightString(width-margin-6,height-76,'USD | Stabilized operations | Change = alternative minus original')
        canvas.setStrokeColor(grid)
        canvas.line(margin+6,38,width-margin-6,38)
        canvas.setFont('Helvetica',7.8)
        canvas.drawString(margin+6,26,'ARC 500 | Preliminary modeled estimates; not a full underwriting forecast. Parentheses indicate negative amounts.')
        canvas.drawString(margin+6,15,'NOI includes entered reserves. Energy savings use constant-price assumptions; excludes unmodeled financing and lease-up costs.')
        canvas.setFont('Helvetica-Bold',8.5)
        canvas.drawRightString(width-margin-6,26,f'PAGE {doc.page} / {len(pages)}')
        canvas.restoreState()

    doc.build(story,onFirstPage=page_decoration,onLaterPages=page_decoration)
    return buffer.getvalue()


PROFORMA_CSS = '''<style>
.proforma-wrap {overflow-x:auto; border:1px solid #d5d5d5; border-radius:5px; margin:12px 0 18px;}
.proforma {border-collapse:collapse; width:100%; min-width:900px; font-family:Arial,sans-serif; font-size:13px; color:#202124; background:#fff;}
.proforma th,.proforma td {border:1px solid #dedede!important; padding:8px 11px!important; vertical-align:middle; line-height:1.35;}
.proforma th {background:#292929!important; color:white!important; font-size:11px; letter-spacing:.04em; text-align:left;}
.proforma td:first-child {width:27%; font-weight:500;}
.proforma td:nth-child(2) {width:28%; color:#606060; font-size:12px;}
.proforma td.value {width:15%; text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap;}
.proforma td.textval {white-space:normal; text-align:left;}
.proforma tr.normal:nth-child(even) td,.proforma tr.detail:nth-child(even) td {background:#fafafa;}
.proforma tr.detail td:first-child {padding-left:25px!important; color:#5b5b5b; font-weight:400;}
.proforma tr.section td {background:#a82430!important; color:#fff!important; font-weight:700; letter-spacing:.04em; padding:10px 12px!important;}
.proforma tr.subtotal td {background:#f4f4f4!important; font-weight:700; border-top:1px solid #aaa!important;}
.proforma tr.total td {background:#fbecee!important; color:#741923; font-weight:700; border-top:2px solid #b62936!important;}
.proforma td.pass {color:#24623c!important; font-weight:700;}
.proforma td.fail {color:#a82430!important; font-weight:700;}
</style>'''


def show_proforma(st,data,original,best,goals):
    st.subheader('Financial feasibility model | Development pro forma')
    st.caption('Original vs. '+('recommended scenario' if best['feasible'] else 'closest tested alternative (not feasible)')+
               ' • USD • Stabilized operations • Change = alternative minus original; parentheses indicate negative values.')
    rows=proforma_rows(data,original,best,goals)
    st.markdown(PROFORMA_CSS+proforma_html(rows),unsafe_allow_html=True)
    csv_col, pdf_col = st.columns(2)
    csv_col.download_button('Download financial feasibility model (Excel-compatible CSV)',proforma_csv(rows),
                            'financial_feasibility_model.csv','text/csv',key='proforma_download')
    try:
        pdf_bytes = proforma_pdf(rows, original, best)
        pdf_col.download_button('Download financial feasibility model (PDF)',pdf_bytes,
                                'financial_feasibility_model.pdf','application/pdf',key='proforma_pdf_download')
        st.caption('PDF: US Letter landscape, white/red styling, automatic page breaks and repeated column headings.')
    except ImportError:
        pdf_col.warning('PDF export requires ReportLab. Install it with: python -m pip install reportlab')
    st.caption('This is a preliminary stabilized pro forma, not a full investment underwriting. Annual amounts equal monthly amounts × 12. '
               'Modeled NOI includes the combined other-expenses/reserves allowance; conventional lender NOI may treat reserves separately. '
               'DSCR, capitalization rate and yield on cost are illustrative, not additional pass/fail tests. '
               'No debt means DSCR is not applicable. No income taxes, construction-period interest, lease-up, sale proceeds, separate capital replacements, '
               'or investor distributions are modeled unless reflected in an existing input. Energy savings use provisional constant-price assumptions. '
               'CSV exports calculated values, not spreadsheet formulas.')


# =====================================================================
# 5. INTERACTIVE DASHBOARD (Streamlit; interface only)
# =====================================================================
def dashboard():
    import streamlit as st
    st.set_page_config(page_title='ARC 500 | Housing feasibility',page_icon='🏙️',layout='wide')
    st.title('Multifamily Development | Feasibility Lab')
    st.caption('ARC 500 • Draft decision-support model • Calculate → Evaluate → Recommend')
    try:
        data=load_data()
    except (OSError,ValueError,KeyError) as exc:
        st.error(f'Data loading failed: {exc}'); st.stop()
    st.sidebar.header('Model settings')
    st.sidebar.caption('All money is USD. Electricity rates and environmental upgrade data are provisional.')
    electricity={}
    with st.sidebar.expander('Electricity prices ($/kWh)'):
        for state,price in ELECTRICITY.items():
            electricity[state]=st.number_input(state,min_value=0.0,max_value=5.0,value=price,step=.01,format='%.3f',key='price_'+state)
    st.sidebar.markdown('**Data loaded**')
    st.sidebar.write(f"{len(data['locations'])} markets · {len(data['construction'])} construction rates · {len(data['strategies'])} upgrade records")
    st.sidebar.info('All calculations are preliminary. Verify zoning, site design, tax estimates, financing and actual energy performance.')
    tab1,tab2,tab3=st.tabs(['01  Development costs','02  Feasibility','03  Alternatives'])

    with tab1:
        st.header('01 / Establish the baseline')
        st.caption('Select a construction market and describe the proposed building.')
        a,b,c=st.columns(3)
        with a:
            states=sorted(data['locations']['state'].unique())
            state=st.selectbox('State',states,index=states.index('Florida') if 'Florida' in states else 0)
            cities=sorted(data['locations'].loc[data['locations']['state']==state,'city'].unique())
            city=st.selectbox('City / construction market',cities,index=cities.index('Orlando') if 'Orlando' in cities else 0,key='city_'+state)
            acreage=st.number_input('Site acreage',min_value=.01,value=2.0,step=.25)
        with b:
            stories=st.number_input('Number of stories',min_value=1,max_value=100,value=5,step=1)
            units=st.number_input('Number of apartment units',min_value=5,max_value=10000,value=100,step=5)
            unit_sf=st.number_input('Average apartment size (SF)',min_value=100,value=800,step=50)
        with c:
            efficiency=st.slider('Net-to-gross building efficiency (%)',min_value=30,max_value=100,value=80)/100
            land=st.number_input('Land acquisition cost ($)',min_value=0,value=2000000,step=100000)
            max_coverage=st.slider('Maximum assumed site coverage (%)',min_value=5,max_value=100,value=65)/100
        p=dict(city=city,state=state,acreage=acreage,stories=int(stories),units=int(units),unit_sf=unit_sf,efficiency=efficiency,land=land,max_coverage=max_coverage)
        base=capability_1(data,p)
        st.caption(f"{base['building_type']} • {base['gross_sf']:,.0f} gross SF • {base['footprint']:,.0f} SF estimated footprint • {base['coverage']:.1%} site coverage • ${base['market']['cost_per_sf']:,.2f}/SF")
        if not base['site_ok']:
            st.warning('Estimated footprint exceeds the selected site coverage limit. Revise acreage, unit count, area or stories. This is not a zoning test.')
        metrics=st.columns(4)
        for col,label,key in zip(metrics,['Hard costs','Soft costs','Land costs','Total development costs'],['hard','soft','land','total']):
            col.metric(label,money(base[key]))
        left,right=st.columns(2)
        bar,pie=cost_charts(base)
        left.plotly_chart(bar,use_container_width=True,theme=None,key='c1bar')
        right.plotly_chart(pie,use_container_width=True,theme=None,key='c1pie')
        with st.expander('Data retrieved for Capability 2 and assumptions'):
            m=base['market']
            st.write(f"Tax rate: {m['effective_tax_rate']:.3%} • Insurance: {money(m['monthly_insurance'])}/unit/month ({'state-average fallback' if m['insurance_fallback'] else 'metro benchmark'}) • Baseline site EUI: {m['site_eui']:.1f} kBtu/SF/year")
            st.write('Low-rise 1–3 stories; mid-rise 4–7; high-rise 8+. Eight stories assigned to high-rise to resolve overlap. Gross area = units × average unit SF / efficiency; acreage constrains footprint rather than determines floor area.')
            soft=data['soft'][['category','default_rate']].copy()
            soft['estimated_cost']=soft['default_rate']*base['hard']
            st.dataframe(soft,use_container_width=True,hide_index=True)
            st.caption('Soft costs use the default percentages of hard cost. Verify RSMeans does not already include these fees.')

    with tab2:
        st.header('02 / Evaluate the project')
        st.caption('The baseline above is carried forward automatically. Change any input to recalculate.')
        a,b,c=st.columns(3)
        with a:
            budget=st.number_input('Maximum total budget ($)',min_value=1,value=25000000,step=250000)
            rent=st.number_input('Desired maximum monthly rent / unit ($)',min_value=1,value=1600,step=50)
            surplus=st.number_input('Desired monthly building cash surplus ($)',min_value=0,value=0,step=1000)
            vacancy=st.slider('Vacancy (%)',0.0,99.0,5.0,step=.5)/100
        with b:
            priority=st.radio('Primary goal',['Financial','Environmental'],horizontal=True)
            target=st.slider('Target site EUI reduction (%)',0,80,20)/100
            owner_share=st.slider('Owner-paid share of electricity (%)',0,100,20)/100
            other_utilities=st.number_input('Other owner utilities ($/unit/month)',min_value=0.0,value=0.0,step=5.0)
        with c:
            completed_value=st.number_input('Estimated completed property market value ($)',min_value=1,value=20000000,step=250000)
            st.caption('User estimate of completed market value, not the land value or an automatic construction-cost proxy.')
            known_tax=st.checkbox('Use known completed-project annual tax instead')
            exact_tax=st.number_input('Known annual property tax ($)',min_value=0.0,value=0.0,step=1000.0) if known_tax else None
            other_expenses=st.number_input('Other operating costs and reserves ($/unit/month)',min_value=0.0,value=0.0,step=5.0)
        st.subheader('Financing and funding')
        a,b=st.columns(2)
        with a:
            loan_yes=st.checkbox('Use a loan',value=True)
            if loan_yes:
                loan_fraction=st.slider('Loan share of revised cost (%)',0,100,70)/100
                interest=st.number_input('Annual interest rate (%)',min_value=0.0,max_value=30.0,value=6.0,step=.25)/100
                years=st.number_input('Amortization term (years)',min_value=1,max_value=50,value=30)
            else:
                loan_fraction,interest,years=0,0,30
        with b:
            funded=st.checkbox('Use equity or grant funding',value=True)
            if funded:
                personal=st.number_input('Personal equity ($)',min_value=0,value=8000000,step=100000)
                investor=st.number_input('Investor equity ($)',min_value=0,value=0,step=100000)
                grants=st.number_input('Grants / subsidies ($)',min_value=0,value=0,step=100000)
            else:
                personal=investor=grants=0
        p.update(value_per_unit=completed_value/units,exact_annual_tax=exact_tax,
                 loan_fraction=loan_fraction,interest=interest,years=int(years))
        goals=dict(budget=budget,rent=rent,surplus=surplus,vacancy=vacancy,priority=priority,target=target,
                   owner_share=owner_share,other_utilities=other_utilities,other_expenses=other_expenses,
                   personal_equity=personal,investor_equity=investor,grants=grants,electricity=electricity)
        st.subheader('Environmental strategies')
        rows=data['strategies'][data['strategies']['state']==state].copy()
        options=rows['upgrade'].tolist()
        labels={r['upgrade']:f"{r['upgrade']} · {r['type']} · ${r['cost_per_unit']:,.0f}/unit · {r['energy_reduction_rate']:.0%}" for _,r in rows.iterrows()}
        names=st.multiselect('Select upgrades (draft assumptions)',options,format_func=lambda x:labels[x],key='upgrades_'+state)
        with st.expander('View all upgrade assumptions'):
            st.dataframe(rows[['upgrade','type','cost_per_unit','energy_reduction_rate']],use_container_width=True,hide_index=True)
        original=capability_2(data,p,goals,package_from_names(data,state,names),base)
        r=original
        st.subheader('Feasibility results')
        cols=st.columns(4)
        cols[0].metric('Revised development cost',money(r['total']),money(r['total']-base['total'])+' added',delta_color='inverse')
        cols[1].metric('Budget balance',money(r['budget_gap']))
        cols[2].metric('Required rent / unit',money(r['required_rent']))
        cols[3].metric('Monthly cash flow',money(r['cash_flow']))
        cols=st.columns(4)
        cols[0].metric('Collected rent / month',money(r['revenue']))
        cols[1].metric('Monthly cash outflows',money(r['recurring']))
        cols[2].metric('Owner energy savings / year',money(r['owner_savings']))
        cols[3].metric('Estimated EUI reduction',f"{r['reduction']:.1%}")
        if r['feasible']:
            st.success('PASS — Budget, funding, rent/cash surplus, energy target and footprint screen are satisfied.')
        else:
            failures=[]
            if r['budget_gap']<-.01: failures.append('budget exceeded')
            if r['funding_gap']>.01: failures.append('funding shortfall')
            if r['cash_flow']<surplus-.01: failures.append('cash surplus/rent target not met')
            if not r['environmental_ok']: failures.append('energy target not met')
            if not r['site_ok']: failures.append('footprint exceeds coverage limit')
            st.warning('NOT FEASIBLE under entered assumptions — '+ '; '.join(failures)+'.')
        st.write(f"Loan principal: **{money(r['loan'])}** · Total funding: **{money(r['funding'])}** · Funding gap: **{money(r['funding_gap'])}**")
        if r['funding']>r['total']+.01:
            st.caption('Funding exceeds cost; planned loan share and its payments are retained. Adjust financing if unused capital will not be drawn.')
        a,b=st.columns(2)
        dev=pd.DataFrame({'Scenario':['Baseline','With upgrades'],'USD':[base['total'],r['total']]})
        a.plotly_chart(bar_chart(dev,'Scenario','USD','Baseline vs. revised development cost','Scenario'),use_container_width=True,theme=None,key='c2dev')
        years_frame=pd.DataFrame({'Years':[1,2,5,10]})
        years_frame['Owner gross savings ($)']=years_frame['Years']*r['owner_savings']
        years_frame['Added development cost ($)']=r['incremental_cost']
        comparison=years_frame.melt(id_vars='Years',var_name='Measure',value_name='USD')
        b.plotly_chart(bar_chart(comparison,'Years','USD','Upgrade investment vs. owner energy savings','Measure'),use_container_width=True,theme=None,key='c2investment')
        a,b=st.columns(2)
        a.plotly_chart(expense_chart(r),use_container_width=True,theme=None,key='c2expenses')
        cash=pd.DataFrame({'Metric':['Collected rent','Cash outflows','Cash flow'],'USD':[r['revenue'],r['recurring'],r['cash_flow']]})
        b.plotly_chart(bar_chart(cash,'Metric','USD','Monthly revenue and cash flow','Metric'),use_container_width=True,theme=None,key='c2cash')
        a,b=st.columns(2)
        e=pd.DataFrame({'Scenario':['Baseline','With upgrades'],'kBtu/year':[r['baseline_energy'],r['revised_energy']]})
        a.plotly_chart(bar_chart(e,'Scenario','kBtu/year','Annual building energy consumption','Scenario'),use_container_width=True,theme=None,key='c2energy')
        b.plotly_chart(savings_chart(r),use_container_width=True,theme=None,key='c2saving')
        with st.expander('Detailed results and long-term savings'):
            st.dataframe(pd.DataFrame({'Metric':['Annual collected revenue','Annual whole-building energy savings','Annual owner energy savings','Added hard cost','Added hard + soft cost','Revised Site EUI','Funding gap','Financial feasibility','Environmental feasibility'],
                'Result':[money(r['revenue']*12),money(r['whole_savings']),money(r['owner_savings']),money(r['upgrade_cost']),money(r['incremental_cost']),f"{r['revised_eui']:.2f} kBtu/SF/year",money(r['funding_gap']),str(r['financial_ok']),str(r['environmental_ok'])]}),hide_index=True,use_container_width=True)
            savings=pd.DataFrame({'Years':[1,2,5,10]})
            savings['Owner gross savings ($)']=savings['Years']*r['owner_savings']
            savings['Owner net savings after added development cost ($)']=savings['Owner gross savings ($)']-r['incremental_cost']
            st.dataframe(savings.round(2),hide_index=True,use_container_width=True)
            st.caption('Assumes constant electricity rates, all-electric energy use and overlapping reductions combined multiplicatively. Fixed CSV savings are reference examples and are recalculated for your building. No discounted cash flow or construction-period interest.')

    with tab3:
        st.header('03 / Find a better strategy')
        st.caption('Keep your goals and funding fixed. Only change the parameters you explicitly allow.')
        a,b,c=st.columns(3)
        with a:
            change_n=st.checkbox('Allow a different unit count')
            n_alt=st.number_input('Alternative number of units',min_value=5,max_value=10000,value=max(5,round(units*.9)),key='alt_n') if change_n else units
            change_sf=st.checkbox('Allow a different apartment size')
            sf_alt=st.number_input('Alternative unit size (SF)',min_value=100,value=max(100,round(unit_sf*.9)),key='alt_sf') if change_sf else unit_sf
        with b:
            change_eff=st.checkbox('Allow improved building efficiency',value=True)
            eff_alt=st.slider('Alternative efficiency (%)',min_value=30,max_value=100,value=min(100,round(efficiency*100)+5),key='alt_eff')/100 if change_eff else efficiency
            change_stories=st.checkbox('Allow a different building height')
            stories_alt=st.number_input('Alternative stories',min_value=1,max_value=100,value=3 if stories!=3 else 5,key='alt_stories') if change_stories else stories
        with c:
            change_fin=st.checkbox('Test alternative financing offer')
            if change_fin:
                frac_alt=st.slider('Alternative loan share (%)',0,100,round(loan_fraction*100),key='alt_loan')/100
                rate_alt=st.number_input('Alternative interest rate (%)',min_value=0.0,max_value=30.0,value=max(0.,interest*100-.5),step=.25,key='alt_rate')/100
                years_alt=st.number_input('Alternative term (years)',min_value=1,max_value=50,value=int(years),key='alt_years')
            else:
                frac_alt,rate_alt,years_alt=loan_fraction,interest,years
        change_upgrades=st.checkbox('Allow different environmental strategies',value=True)
        allowed=st.multiselect('Strategies permitted in the search',options,default=options,key='allowed_'+state) if change_upgrades else names
        st.caption('Exclude measures that cannot work on your site. The model cannot check actual passive-design or equipment compatibility.')
        st.subheader('Nearby construction and operating markets')
        radius=st.slider('Search radius (straight-line miles)',0,500,50,step=5)
        nearby=nearby_markets(data,p,goals,radius,names)
        sites=[dict(city=city,state=state,land=land,acreage=acreage,value_per_unit=p['value_per_unit'],exact_annual_tax=exact_tax)]
        if nearby.empty:
            st.info('No other supported construction markets within this radius.')
        else:
            display=nearby[['market','distance_miles','cost_per_sf','construction_savings','monthly_opex']].copy()
            display['monthly_opex_savings']=r['operating_expenses']-display['monthly_opex']
            st.dataframe(display.round(2),use_container_width=True,hide_index=True)
            st.caption('Construction savings hold gross SF constant. Operating costs use the same size, rent, completed value per unit and selected upgrades with local benchmarks; excludes debt and alternative land cost. An exact tax override is not transferred.')
            a,b=st.columns(2)
            chart_rows=pd.concat([pd.DataFrame({'market':[city+', '+state],'cost_per_sf':[base['market']['cost_per_sf']],'monthly_opex':[r['operating_expenses']]}),nearby.head(10)],ignore_index=True)
            a.plotly_chart(bar_chart(chart_rows,'cost_per_sf','market','Construction rate comparison ($/SF)',orientation='h'),use_container_width=True,theme=None,key='c3rate')
            b.plotly_chart(bar_chart(chart_rows,'monthly_opex','market','Monthly operating cost comparison ($)',orientation='h'),use_container_width=True,theme=None,key='c3opex')
            coords=pd.concat([pd.DataFrame({'market':[city+', '+state],'longitude':[base['market']['longitude']],'latitude':[base['market']['latitude']],'cost_per_sf':[base['market']['cost_per_sf']],'distance_miles':[0]}),nearby],ignore_index=True)
            geo=px.scatter(coords,x='longitude',y='latitude',color='cost_per_sf',hover_name='market',hover_data=['distance_miles'],title='Geographic locations of construction markets',color_continuous_scale='Reds')
            geo.update_traces(marker_size=12); geo.update_layout(coloraxis_colorbar_title='$/SF')
            st.plotly_chart(style(geo),use_container_width=True,theme=None,key='c3geo')
            choices=st.multiselect('Select up to three alternative sites to evaluate fully',nearby['market'].tolist(),max_selections=3,key='sites_'+state+'_'+city)
            for choice in choices:
                row=nearby.loc[nearby['market']==choice].iloc[0]
                with st.expander('Site inputs — '+choice,expanded=True):
                    a,b,c=st.columns(3)
                    alt_land=a.number_input('Land acquisition cost ($)',min_value=0.0,value=None,step=100000.,key='land_'+choice,placeholder='Enter site estimate')
                    alt_acre=b.number_input('Site acreage',min_value=.01,value=float(acreage),step=.25,key='acre_'+choice)
                    alt_value=c.number_input('Completed market value / unit ($)',min_value=1.0,value=float(p['value_per_unit']),step=10000.,key='value_'+choice)
                    if alt_land is None:
                        st.warning('Enter a land cost to include this site in full feasibility testing.')
                    else:
                        sites.append(dict(city=row['city'],state=row['state'],land=alt_land,acreage=alt_acre,value_per_unit=alt_value,exact_annual_tax=None))
        n_options=sorted(set([int(units),int(n_alt)])); sf_options=sorted(set([unit_sf,sf_alt]))
        eff_options=sorted(set([efficiency,eff_alt])); story_options=sorted(set([int(stories),int(stories_alt)]))
        fin_options=list(dict.fromkeys([(loan_fraction,interest,int(years)),(frac_alt,rate_alt,int(years_alt))]))
        # Signature prevents showing outdated recommendations after inputs change.
        signature=repr((p,goals,tuple(names),sites,n_options,sf_options,eff_options,story_options,fin_options,tuple(allowed),change_upgrades))
        if st.button('Run alternative scenario search',type='primary'):
            with st.spinner('Comparing permitted development scenarios…'):
                results=capability_3(data,p,goals,original,sites,n_options,sf_options,eff_options,story_options,fin_options,allowed,change_upgrades)
            st.session_state['search']=(signature,results)
        if 'search' in st.session_state:
            old_signature,results=st.session_state['search']
            if old_signature!=signature:
                st.info('Inputs changed. Run the search again to update the recommendations.')
            else:
                best=results[0]
                st.subheader('Recommended scenario' if best['feasible'] else 'Closest tested alternative — not feasible')
                st.write(f"**{len(results):,}** unique scenarios evaluated after upgrade-package screening · **{sum(x['feasible'] for x in results):,}** meet all constraints")
                if not best['feasible']:
                    st.warning('No tested scenario meets all goals. The closest option is ranked by normalized constraint violations; it is not a feasible recommendation.')
                cols=st.columns(4)
                cols[0].metric('Development cost',money(best['total']),money(best['total']-r['total']),delta_color='inverse')
                cols[1].metric('Required rent / unit',money(best['required_rent']),money(best['required_rent']-r['required_rent']),delta_color='inverse')
                cols[2].metric('Monthly cash flow',money(best['cash_flow']),money(best['cash_flow']-r['cash_flow']))
                cols[3].metric('EUI reduction',f"{best['reduction']:.1%}",f"{(best['reduction']-r['reduction'])*100:+.1f} pp")
                details=[('City','city',str),('State','state',str),('Stories','stories',str),('Building type','building_type',str),('Units','units',str),('Average unit SF','unit_sf',str),('Site acres','acreage',str),('Efficiency','efficiency',lambda x:f'{x:.0%}'),('Gross SF','gross_sf',lambda x:f'{x:,.0f}'),('Site coverage','coverage',lambda x:f'{x:.1%}'),('Land cost','land',money),('Loan share','loan_fraction',lambda x:f'{x:.0%}'),('Interest','interest',lambda x:f'{x:.2%}'),('Years','years',str),('Funding gap','funding_gap',money),('Budget balance','budget_gap',money),('Financial feasibility','financial_ok',str),('Environmental feasibility','environmental_ok',str),('Footprint screen','site_ok',str)]
                st.dataframe(pd.DataFrame([{'Parameter':label,'Original':fmt(r[key]),'Alternative':fmt(best[key])} for label,key,fmt in details]),hide_index=True,use_container_width=True)
                st.write('**Original upgrades:** '+(', '.join(r['strategies']) or 'None'))
                st.write('**Recommended upgrades:** '+(', '.join(best['strategies']) or 'None'))
                a,b=st.columns(2)
                a.plotly_chart(compare_chart(r,best,[('Hard','hard'),('Soft','soft'),('Land','land'),('Total','total')],'Development cost comparison'),use_container_width=True,theme=None,key='c3cost')
                b.plotly_chart(compare_chart(r,best,[('Rent / unit','required_rent')],'Required rent comparison'),use_container_width=True,theme=None,key='c3rent')
                a,b=st.columns(2)
                a.plotly_chart(compare_chart(r,best,[('Operating expenses','operating_expenses'),('Debt payments','installment'),('Cash flow','cash_flow')],'Monthly financial comparison'),use_container_width=True,theme=None,key='c3monthly')
                b.plotly_chart(compare_chart(r,best,[('Annual consumption','revised_energy')],'Annual energy comparison','kBtu/year'),use_container_width=True,theme=None,key='c3energy')
                table=pd.DataFrame([{'Market':x['city']+', '+x['state'],'Stories':x['stories'],'Units':x['units'],'Unit SF':x['unit_sf'],'Efficiency (%)':100*x['efficiency'],'Total cost ($)':x['total'],'Required rent ($)':x['required_rent'],'Cash flow ($/mo)':x['cash_flow'],'EUI reduction (%)':100*x['reduction'],'Feasible':x['feasible'],'Upgrades':'; '.join(x['strategies'])} for x in results])
                show_proforma(st,data,r,best,goals)
                st.subheader('Top 10 tested scenarios')
                st.dataframe(table.head(10).round(2),hide_index=True,use_container_width=True)
                st.download_button('Download all scenario results (CSV)',table.to_csv(index=False),'scenario_results.csv','text/csv')
                st.caption('Financial priority minimizes required rent; environmental priority maximizes EUI reduction relative to each candidate baseline. Both must satisfy all entered constraints. Layout size changes also affect total energy, shown separately. Rankings apply only to tested inputs, not all possible designs.')
        else:
            st.info('Choose your permitted alternatives and click Run alternative scenario search.')
    st.divider()
    st.caption('Draft educational model • RSMeans, tax, insurance, EUI and upgrade estimates are supplied in your CSV files. No live APIs are required.')


if __name__=='__main__':
    dashboard()
